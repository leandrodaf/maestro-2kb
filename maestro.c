// MAESTRO 2KB: a transformer that composes music inside an Arduino Uno and
// plays it as it thinks.
//
// The chip has 2048 bytes of memory and no way to multiply anything but one
// byte by another. In it runs the same thing that is behind the large language
// models, small: embeddings, self-attention with a cache of keys and values, a
// layer of neurons, a softmax and a die. It was trained on chorale melodies of
// J. S. Bach and on old hymn tunes. Nothing it plays is stored in it.
//
// To read it in order: `think` is the whole model, `attend` is the attention,
// `choose` rolls the die, `learn` is what the two buttons do. What is after
// that is the bench: a buzzer, a display, a strip of lights, a keypad.
//
//   D9        the buzzer, through 100 Ω
//   D6        the strip of eight lights, through 470 Ω
//   A4, A5    SDA and SCL of the display
//   A0        the knob: from strict to wild
//   A1        a button to ground: more like this
//   A2        a button to ground: less like this
//   D12       a button to ground: another tune
//   D2 to D5  the rows of the keypad, from the top
//   D7, D8, D10, D11  its columns, from the left
//   D13       the light on the board, on while it thinks
//   D1        the serial port, 115200 baud: what it chose, for the plotter
//
// Type a number to hear the tune with that number. The same number, with the
// knob at the same place, is the same tune, on any Uno and on any computer.
//
// avr-gcc -mmcu=atmega328p -DF_CPU=16000000UL -Os -std=gnu11 -o maestro.elf maestro.c
// avr-objcopy -O ihex -R .eeprom maestro.elf maestro.hex
//
// It is an Arduino sketch too: the same file, named maestro.ino.

#include <avr/eeprom.h>
#include <avr/interrupt.h>
#include <avr/io.h>
#include <avr/pgmspace.h>
#include <avr/sleep.h>
#include <stdint.h>

// ------------------------------------------------------------- the model

#define WIDTH 32   // numbers that stand for a note as it goes through
#define LAYERS 2   // times it looks back and thinks
#define HEADS 2    // things it looks for at once, each time
#define HEAD 4     // numbers in a question, a label and an answer of a head
#define INNER 64   // neurons in each layer
#define WINDOW 32  // notes it remembers
#define KEYS (HEADS * HEAD)

#define PITCHES 25          // A3 to A5, by semitones
#define REST PITCHES        // a silence
#define END (PITCHES + 1)   // the tune is over
#define MAJOR (PITCHES + 2) // how a tune begins: only given, never chosen
#define MINOR (PITCHES + 3)
#define LENGTHS 8
#define NONE LENGTHS // the length of a beginning
#define PLACES 40    // sixteenths of a bar: 16 of 4/4, 12 of 3/4, 12 of 6/8

// What was learned: a byte for each weight, where 64 is 1.0. The numbers are
// at the end of this file, and stay in flash.
struct Layer {
    int8_t ask[KEYS][WIDTH], label[KEYS][WIDTH], tell[KEYS][WIDTH], join[WIDTH][KEYS];
    int8_t near[HEADS][WINDOW]; // how much an age is worth, by itself
    int8_t up[INNER][WIDTH], lift[INNER], down[WIDTH][INNER];
};
struct Model {
    int8_t pitch[PITCHES + 4][WIDTH], length[LENGTHS + 1][WIDTH], place[PLACES][WIDTH];
    struct Layer layer[LAYERS];
    int8_t say[PITCHES + 2][WIDTH], say_lift[PITCHES + 2];
    int8_t last[LENGTHS][WIDTH], last_lift[LENGTHS];
};
extern const struct Model model PROGMEM;

#define FLASH(at) ((int8_t)pgm_read_byte(&(at)))

static int8_t x[WIDTH]; // the note, as the model sees it so far

// The memory of the attention: for each note it remembers, in each layer, a
// label to be found by and what it tells whoever finds it. A new note takes
// the place of the oldest.
static int8_t labels[LAYERS][WINDOW][KEYS], tales[LAYERS][WINDOW][KEYS];
static uint8_t now, seen; // where the newest note is, and how many there are

static uint8_t look[WINDOW]; // how much it looked at each, newest first

static int8_t fit(int16_t value) { return value > 127 ? 127 : value < -127 ? -127 : value; }

// The one thing it does all the time, 14 ticks for each weight: a row of them
// in flash times a row of numbers in memory, all added up, over 64.
static int16_t row(const int8_t *weights, const int8_t *numbers, uint8_t count) {
#ifdef PLAIN
    int32_t sum = 32;
    while (count--) sum += (int16_t)((int8_t)pgm_read_byte(weights++) * *numbers++);
    return sum >> 6;
#else
    // The same in the chip's own words, 14 ticks for each weight. `muls` leaves
    // its product in r1:r0 and its sign in the carry; the sum is of 24 bits.
    uint8_t weight, number, high = 0;
    uint16_t low = 32;
    __asm__ volatile(
        "1: lpm  %[w], Z+    \n"
        "   ld   %[n], X+    \n"
        "   muls %[w], %[n]  \n"
        "   sbc  %[n], %[n]  \n" // 0, or -1 for a product under zero
        "   add  %A[s], r0   \n"
        "   adc  %B[s], r1   \n"
        "   adc  %[h], %[n]  \n"
        "   dec  %[c]        \n"
        "   brne 1b          \n"
        // Over 64 is times 4 and without the last byte.
        "   lsl  %A[s]       \n"
        "   rol  %B[s]       \n"
        "   rol  %[h]        \n"
        "   lsl  %A[s]       \n"
        "   rol  %B[s]       \n"
        "   rol  %[h]        \n"
        "   mov  %A[s], %B[s]\n"
        "   mov  %B[s], %[h] \n"
        "   clr  __zero_reg__\n"
        : [s] "+r"(low), [h] "+r"(high), [w] "=&d"(weight), [n] "=&d"(number),
          [c] "+r"(count), "+z"(weights), "+x"(numbers)
        :
        : "r0", "memory");
    return (int16_t)low;
#endif
}

// 2047 halved sixteen times on the way to its half: 2047 × 2^(-n/16).
static const uint16_t CURVE[16] PROGMEM = {2047, 1960, 1877, 1798, 1721, 1648, 1578, 1512,
                                           1447, 1386, 1327, 1271, 1217, 1166, 1116, 1069};

// What a choice weighs that is `behind` the best one: half for each 16. This
// is the `exp` of a softmax, in base two.
static uint16_t weigh(uint16_t behind) {
    uint8_t halvings = behind >> 4;
    return behind >= 176 ? 0 : pgm_read_word(&CURVE[behind & 15]) >> halvings;
}

// Softmax: turns scores into shares of 255.
static void divide(const int16_t *scores, uint8_t *shares, uint8_t count) {
    int16_t best = scores[0];
    for (uint8_t n = 1; n < count; n++)
        if (scores[n] > best) best = scores[n];
    uint16_t total = 0;
    for (uint8_t n = 0; n < count; n++) total += shares[n] = weigh(best - scores[n]) >> 3;
    for (uint8_t n = 0; n < count; n++) shares[n] = shares[n] * 255U / total;
}

// Self-attention. The note asks a question. Each note before it, and itself,
// has a label: the better the label answers, the more the note listens to what
// that one has to tell. Two heads do it at once, each with a question of its
// own, and what they heard is added to the note.
static void attend(const struct Layer *w, uint8_t layer) {
    int8_t question[KEYS], heard[KEYS];
    int8_t(*label)[KEYS] = labels[layer], (*tale)[KEYS] = tales[layer];
    for (uint8_t n = 0; n < KEYS; n++) {
        question[n] = fit(row(w->ask[n], x, WIDTH));
        label[now][n] = fit(row(w->label[n], x, WIDTH));
        tale[now][n] = fit(row(w->tell[n], x, WIDTH));
    }
    for (uint8_t first = 0; first < KEYS; first += HEAD) {
        int16_t score[WINDOW];
        uint8_t share[WINDOW];
        for (uint8_t age = 0; age < seen; age++) {
            const int8_t *answer = &label[(uint8_t)(now - age) % WINDOW][first];
            int32_t match = 0;
            for (uint8_t n = 0; n < HEAD; n++) match += (int16_t)(question[first + n] * answer[n]);
            score[age] = (int16_t)(match >> 6) + FLASH(w->near[first / HEAD][age]);
        }
        divide(score, share, seen);
        for (uint8_t n = first; n < first + HEAD; n++) {
            int16_t sum = 128;
            for (uint8_t age = 0; age < seen; age++)
                sum += share[age] * tale[(uint8_t)(now - age) % WINDOW][n];
            heard[n] = sum >> 8;
        }
        // What the display and the lights show: the last layer, all heads.
        if (layer == LAYERS - 1)
            for (uint8_t age = 0; age < seen; age++) look[age] += share[age] / HEADS;
    }
    for (uint8_t n = 0; n < WIDTH; n++) x[n] = fit(x[n] + fit(row(w->join[n], heard, KEYS)));
}

// The neurons: each looks for one thing in the note, stays quiet if it is not
// there, and changes the note if it is.
static void reckon(const struct Layer *w) {
    int8_t neurons[INNER];
    for (uint8_t n = 0; n < INNER; n++) {
        int8_t fires = fit(row(w->up[n], x, WIDTH) + FLASH(w->lift[n]));
        neurons[n] = fires > 0 ? fires : 0;
    }
    for (uint8_t n = 0; n < WIDTH; n++) x[n] = fit(x[n] + fit(row(w->down[n], neurons, INNER)));
}

static int16_t taste[WIDTH]; // what the buttons taught it: see `learn`

// The whole model: one note goes in, and `x` is what it makes of the tune so
// far. `place` is where in the bar the next note falls.
static void think(uint8_t pitch, uint8_t length, uint8_t place) {
    now = (now + 1) % WINDOW;
    if (seen < WINDOW) seen++;
    for (uint8_t age = 0; age < WINDOW; age++) look[age] = 0;
    for (uint8_t n = 0; n < WIDTH; n++)
        x[n] = fit(FLASH(model.pitch[pitch][n]) + FLASH(model.length[length][n]) +
                    FLASH(model.place[place][n]));
    for (uint8_t layer = 0; layer < LAYERS; layer++) {
        attend(&model.layer[layer], layer);
        reckon(&model.layer[layer]);
    }
    for (uint8_t n = 0; n < WIDTH; n++) x[n] = fit(x[n] + (taste[n] >> 4));
}

// ----------------------------------------------------------- the choice

static uint16_t dice = 1;

static uint16_t roll(void) {
    dice ^= dice << 7;
    dice ^= dice >> 9;
    dice ^= dice << 8;
    return dice;
}

static uint8_t heat = 16;                // sixteenths: 16 is as it learned, less is stricter
static uint8_t chance;                   // how likely what it chose was, in percent
static uint8_t odds[PITCHES + 2];        // the shares of each choice, of 255

// Scores every choice by what is in `x` and rolls the die among them.
static uint8_t choose(const int8_t (*weights)[WIDTH], const int8_t *lift, uint8_t count,
                      uint8_t is_banned) {
    int16_t score[PITCHES + 2], best = -32767;
    uint16_t total = 0;
    for (uint8_t n = 0; n < count; n++) {
        score[n] = row(weights[n], x, WIDTH) + FLASH(lift[n]);
        if (n != is_banned && score[n] > best) best = score[n];
    }
    // The heat divides how far each is behind the best.
    uint8_t cold = 256 / heat;
    for (uint8_t n = 0; n < count; n++) {
        uint16_t behind = best - score[n];
        if (behind > 1000) behind = 1000;
        score[n] = n == is_banned ? 0 : weigh(behind * cold >> 4);
        total += score[n];
    }
    uint16_t at = (uint32_t)roll() * total >> 16;
    uint8_t chosen = 0;
    for (uint8_t n = 0; n < count; n++) odds[n] = score[n] * 255UL / total;
    while (at >= (uint16_t)score[chosen]) at -= score[chosen++];
    chance = score[chosen] * 100UL / total;
    return chosen;
}

// --------------------------------------------------- learning on the chip

// Which way `taste` would have to move to make the last choices likelier.
static int16_t trail[WIDTH];

// Adds to `pull` how the numbers in `x` would change to make `chosen` likelier
// among the choices that were just weighed: towards its row of weights, and
// away from every other by how likely that one was.
static void regret(const int8_t (*weights)[WIDTH], uint8_t count, uint8_t chosen, int8_t *pull) {
    for (uint8_t n = 0; n < WIDTH; n++) {
        int32_t sum = 255L * FLASH(weights[chosen][n]);
        for (uint8_t other = 0; other < count; other++)
            sum -= (int16_t)FLASH(weights[other][n]) * odds[other];
        pull[n] = fit(pull[n] + (int16_t)(sum >> 9));
    }
}

// Keeps that in `trail`, where the notes before fade by an eighth each time: a
// person who presses a button means what was just heard, not only one note.
static void remember(const int8_t *pull) {
    for (uint8_t n = 0; n < WIDTH; n++) trail[n] += pull[n] - trail[n] / 8;
}

// The two buttons. One step of gradient: what was just played becomes more
// likely, or less. It is REINFORCE, with the person as the reward. It moves
// the 32 numbers of `taste`, in memory; the weights in flash stay as they are.
static void learn(int8_t reward) {
    for (uint8_t n = 0; n < WIDTH; n++) {
        int16_t next = taste[n] + reward * trail[n];
        taste[n] = next > 1023 ? 1023 : next < -1023 ? -1023 : next;
    }
}

// ------------------------------------------------------------- the clock

static volatile uint16_t ticks; // of 1.024 ms
#define SIXTEENTH 122           // ticks in a sixteenth note: 120 beats a minute

ISR(TIMER0_OVF_vect) { ticks++; }

static uint16_t clock(void) {
    cli();
    uint16_t is = ticks;
    sei();
    return is;
}

// Sleeps until the next tick: nothing else wakes the chip.
static void rest(void) {
    sleep_enable();
    sleep_cpu();
    sleep_disable();
}

// ------------------------------------------------------------ the buzzer

// How far timer 1 counts, at 2 MHz, for half a turn of each note.
static const uint16_t TURN[PITCHES] PROGMEM = {
    4544, 4289, 4049, 3821, 3607, 3404, 3213, 3033, 2862, 2702, 2550, 2407, 2272,
    2144, 2024, 1910, 1803, 1702, 1606, 1516, 1431, 1350, 1275, 1203, 1135};

static void sound(uint8_t pitch) {
    if (pitch < PITCHES) {
        OCR1A = pgm_read_word(&TURN[pitch]);
        TCNT1 = 0;
        TCCR1A = 1 << COM1A0; // pin 9 turns over by itself each time
    } else {
        TCCR1A = 0;
        PORTB &= ~(1 << PB1);
    }
}

// -------------------------------------------------------- the serial port

static void put(char letter) {
    while (!(UCSR0A & 1 << UDRE0));
    UDR0 = letter;
}

static void print(const char *text) { // text in flash
    for (char letter; (letter = pgm_read_byte(text)); text++) put(letter);
}

static void print_number(uint16_t number) {
    char digits[5];
    uint8_t count = 0;
    do digits[count++] = '0' + number % 10;
    while (number /= 10);
    while (count) put(digits[--count]);
}

// ------------------------------------------------------------ the lights

// Eight lights, WS2812, for the last eight notes, the newest at the right end.
// A bit is 20 ticks of the clock, high for 5 of them for a 0 and for 13 for a
// 1, so the bits go out in assembly and with interrupts off.
static void send_lights(const uint8_t *bytes, uint8_t count) {
    uint8_t high = PORTD | 1 << PD6, low = PORTD & ~(1 << PD6);
    uint8_t next, bit = 8, value = *bytes++;
    cli();
    __asm__ volatile(
        "    mov  %[next], %[low]  \n"
        "0:  out  %[port], %[high] \n" //  0   up
        "    sbrc %[value], 7      \n"
        "    mov  %[next], %[high] \n"
        "    rjmp .+0              \n"
        "    out  %[port], %[next] \n" //  5   down, for a 0
        "    mov  %[next], %[low]  \n"
        "    dec  %[bit]           \n"
        "    breq 1f               \n"
        "    lsl  %[value]         \n"
        "    rjmp .+0              \n"
        "    nop                   \n"
        "    out  %[port], %[low]  \n" // 13   down, for a 1
        "    rjmp .+0              \n"
        "    rjmp .+0              \n"
        "    rjmp 0b               \n"
        "1:  ldi  %[bit], 8        \n"
        "    ld   %[value], %a[at]+\n"
        "    out  %[port], %[low]  \n" // 13   down, for a 1
        "    nop                   \n"
        "    dec  %[count]         \n"
        "    rjmp .+0              \n"
        "    brne 0b               \n"
        : [at] "+e"(bytes), [value] "+r"(value), [bit] "+d"(bit), [next] "=&r"(next),
          [count] "+r"(count)
        : [port] "I"(_SFR_IO_ADDR(PORTD)), [high] "r"(high), [low] "r"(low));
    sei();
}

// The colour of each of the twelve notes, around the wheel: green, red, blue.
static const uint8_t COLOURS[12][3] PROGMEM = {
    {0, 63, 0},  {16, 47, 0}, {31, 31, 0}, {47, 16, 0}, {63, 0, 0},  {47, 0, 16},
    {31, 0, 31}, {16, 0, 47}, {0, 0, 63},  {0, 16, 47}, {0, 31, 31}, {0, 47, 16}};

// ----------------------------------------------------------- the display

#define SHOWN 32 // notes it draws, if they fit
static struct {
    uint8_t pitch, length, look;
} roll_of[SHOWN]; // the last notes, in a ring
static uint8_t newest;

static const uint8_t DURATION[LENGTHS] PROGMEM = {1, 2, 3, 4, 6, 8, 12, 16};

static void bus(uint8_t what) {
    TWCR = what | 1 << TWINT | 1 << TWEN;
    while (!(TWCR & 1 << TWINT));
}

static void send(uint8_t value) {
    TWDR = value;
    bus(0);
}

static void talk(uint8_t what) { // 0x00: commands follow, 0x40: dots follow
    bus(1 << TWSTA);
    send(0x3c << 1);
    send(what);
}

static void done(void) {
    TWCR = 1 << TWINT | 1 << TWSTO | 1 << TWEN;
    while (TWCR & 1 << TWSTO);
}

static void area(uint8_t left, uint8_t right, uint8_t top, uint8_t bottom) {
    talk(0x00);
    send(0x21), send(left), send(right);
    send(0x22), send(top), send(bottom);
    done();
}

static const uint8_t WAKE[] PROGMEM = {
    0xae, 0xd5, 0x80, 0xa8, 0x3f, 0xd3, 0x00, 0x40, 0x8d, 0x14, // set up, its own high voltage
    0x20, 0x01,                                                 // bytes go down, then right
    0xa1, 0xc8, 0xda, 0x12, 0x81, 0xcf, 0xd9, 0xf1, 0xdb, 0x40, 0xa4, 0xa6};

static void wake_display(void) {
    talk(0x00);
    for (uint8_t n = 0; n < sizeof WAKE; n++) send(pgm_read_byte(&WAKE[n]));
    done();
    area(0, 127, 0, 7);
    talk(0x40);
    for (uint16_t n = 0; n < 1024; n++) send(0);
    done();
    talk(0x00);
    send(0xaf);
    done();
}

// Letters of five columns: only the ones it writes.
static const char LETTERS[] PROGMEM = "0123456789ABCDEFGNoT#%.-";
static const uint8_t SHAPES[][5] PROGMEM = {
    {0x3e, 0x51, 0x49, 0x45, 0x3e}, {0x00, 0x42, 0x7f, 0x40, 0x00}, {0x42, 0x61, 0x51, 0x49, 0x46},
    {0x21, 0x41, 0x45, 0x4b, 0x31}, {0x18, 0x14, 0x12, 0x7f, 0x10}, {0x27, 0x45, 0x45, 0x45, 0x39},
    {0x3c, 0x4a, 0x49, 0x49, 0x30}, {0x01, 0x71, 0x09, 0x05, 0x03}, {0x36, 0x49, 0x49, 0x49, 0x36},
    {0x06, 0x49, 0x49, 0x29, 0x1e}, {0x7e, 0x11, 0x11, 0x11, 0x7e}, {0x7f, 0x49, 0x49, 0x49, 0x36},
    {0x3e, 0x41, 0x41, 0x41, 0x22}, {0x7f, 0x41, 0x41, 0x22, 0x1c}, {0x7f, 0x49, 0x49, 0x49, 0x41},
    {0x7f, 0x09, 0x09, 0x09, 0x01}, {0x3e, 0x41, 0x49, 0x49, 0x7a}, {0x7f, 0x04, 0x08, 0x10, 0x7f},
    {0x38, 0x44, 0x44, 0x44, 0x38}, {0x01, 0x01, 0x7f, 0x01, 0x01}, {0x14, 0x7f, 0x14, 0x7f, 0x14},
    {0x23, 0x13, 0x08, 0x64, 0x62}, {0x00, 0x60, 0x60, 0x00, 0x00}, {0x08, 0x08, 0x08, 0x08, 0x08}};

static void write(char letter) {
    uint8_t which = 0;
    for (char there; (there = pgm_read_byte(&LETTERS[which])) && there != letter;) which++;
    for (uint8_t n = 0; n < 5; n++)
        send(which < sizeof LETTERS - 1 ? pgm_read_byte(&SHAPES[which][n]) : 0);
    send(0);
}

static void write_number(uint16_t number, uint8_t width) {
    char digits[5];
    for (uint8_t n = 0; n < width; n++, number /= 10) digits[n] = number || !n ? '0' + number % 10 : ' ';
    while (width) write(digits[--width]);
}

static const char NAMES[] PROGMEM = "A A#B C C#D D#E F F#G G#";

// The top line: the tune, the note, how likely it was, and the heat.
static void draw_line(uint16_t tune, uint8_t pitch, uint8_t likely) {
    area(0, 125, 0, 0);
    talk(0x40);
    write('N'), write('o'), write(' ');
    write_number(tune, 5);
    write(' ');
    if (pitch < PITCHES) {
        write(pgm_read_byte(&NAMES[pitch % 12 * 2]));
        write(pgm_read_byte(&NAMES[pitch % 12 * 2 + 1]));
        write('0' + (pitch + 57) / 12 - 1);
    } else {
        write('-'), write('-'), write('-');
    }
    write_number(likely, 4);
    write('%'), write(' ');
    uint8_t tenths = (heat * 10 + 8) / 16;
    write('T'), write('0' + tenths / 10), write('.'), write('0' + tenths % 10);
    done();
}

// Under it, the tune as a piano roll, a column of dots for each sixteenth, and
// at the bottom how much it looked at each note to choose the one that sounds.
static void draw_roll(void) {
    // From how far back the notes fill the glass.
    uint8_t age = 0, width = 0;
    while (age < SHOWN) {
        uint8_t length = roll_of[(uint8_t)(newest - age) % SHOWN].length;
        if (!length || width + length > 128) break;
        width += length;
        age++;
    }
    area(0, 127, 1, 7);
    talk(0x40);
    uint8_t column = 0;
    while (age--) {
        uint8_t at = (uint8_t)(newest - age) % SHOWN;
        uint8_t row = (PITCHES - 1 - roll_of[at].pitch) * 2; // from the top, 0 to 48
        uint8_t is_note = roll_of[at].pitch < PITCHES;
        uint8_t bar = roll_of[at].look / 16;
        if (roll_of[at].look && !bar) bar = 1;
        if (bar > 7) bar = 7;
        for (uint8_t left = roll_of[at].length; left; left--, column++) {
            uint8_t is_gap = left == 1; // which tells two notes apart
            for (uint8_t band = 0; band < 6; band++) {
                uint8_t dots = is_note && !is_gap && row / 8 == band ? 3 << row % 8 : 0;
                if (is_note && !is_gap && row == 48 && band == 5) dots = 0x80;
                send(dots);
            }
            send(is_gap ? 0 : (uint8_t)(0xff << (8 - bar)));
        }
    }
    for (; column < 128; column++)
        for (uint8_t band = 0; band < 7; band++) send(0);
    done();
}

// The strip: the last eight notes, each in its colour, and as bright as it was
// looked at.
static void draw_lights(void) {
    uint8_t lights[8 * 3 + 1];
    for (uint8_t age = 0; age < 8; age++) {
        uint8_t at = (uint8_t)(newest - age) % SHOWN, bright = roll_of[at].look;
        uint8_t is_note = roll_of[at].length && roll_of[at].pitch < PITCHES;
        bright = age ? (bright > 247 ? 255 : bright + 8) : 128; // the newest is the one that sounds
        for (uint8_t n = 0; n < 3; n++) {
            uint8_t colour = is_note ? pgm_read_byte(&COLOURS[(roll_of[at].pitch + 9) % 12][n]) : 0;
            lights[(7 - age) * 3 + n] = colour * bright >> 8;
        }
    }
    send_lights(lights, 8 * 3);
}

// ------------------------------------------------------------- the hands

// The keypad plays the white notes from middle C up, as they are read: 1 2 3 A
// is C D E F. After the thirteen of them come 0, #  and D.
#define ONE 0        // the first note
#define PAUSE 13     // 0
#define FORGET 14    // #
#define GO_ON 15     // D
#define MORE 16      // and the three buttons
#define LESS 17
#define ANOTHER 18
#define TYPED 19     // a number came by the serial port
#define NOTHING 255
static const uint8_t WHITE[13] PROGMEM = {3, 5, 7, 8, 10, 12, 14, 15, 17, 19, 20, 22, 24};

// The first tune after power-on. We chose which of its first 3000 to open with,
// by its shape and by hand; every one after it comes as it comes.
static uint16_t tune = 1531;
static volatile uint16_t typing;
static volatile uint8_t is_typed;

ISR(USART_RX_vect) {
    uint8_t letter = UDR0;
    if (letter >= '0' && letter <= '9') {
        typing = typing * 10 + letter - '0';
        is_typed = 1;
    } else if (is_typed == 1) {
        is_typed = 2;
    }
}

// Which key or button is held now.
static uint8_t scan(void) {
    uint8_t held = NOTHING;
    for (uint8_t r = 0; r < 4; r++) {
        DDRD |= 1 << (PD2 + r); // pulls this row to ground
        for (uint8_t n = 0; n < 16; n++) __asm__ volatile("nop");
        if (!(PIND & 1 << PD7)) held = r * 4;
        if (!(PINB & 1 << PB0)) held = r * 4 + 1;
        if (!(PINB & 1 << PB2)) held = r * 4 + 2;
        if (!(PINB & 1 << PB3)) held = r * 4 + 3;
        DDRD &= ~(1 << (PD2 + r));
    }
    if (!(PINC & 1 << PC1)) held = MORE;
    if (!(PINC & 1 << PC2)) held = LESS;
    if (!(PINB & 1 << PB4)) held = ANOTHER;
    return held;
}

static uint8_t held = NOTHING; // what is held, once it stopped bouncing

// The taste, kept in the EEPROM, which holds with no power. The last byte says
// that a maestro wrote the others: an Uno may have had another program before.
#define WRITTEN 0x4d
static uint8_t kept[sizeof taste + 1] EEMEM;

// A tick of the clock: sleeps to the next, and says what was just pressed.
static uint8_t tick(void) {
    static uint8_t last = NOTHING, same, at;
    rest();

    // What it learned goes to the EEPROM a byte at a time, and only what
    // changed, so the music never waits.
    if (eeprom_is_ready()) {
        eeprom_update_byte(&kept[at], at < sizeof taste ? ((uint8_t *)taste)[at] : WRITTEN);
        at = (at + 1) % sizeof kept;
    }
    if (is_typed == 2) {
        tune = typing;
        typing = 0;
        is_typed = 0;
        return TYPED;
    }
    uint8_t is = scan();
    if (is != last) {
        last = is;
        same = 0;
    } else if (same < 12 && ++same == 12 && is != held) {
        held = is;
        return is;
    }
    return NOTHING;
}

// ------------------------------------------------------------- the player

static uint8_t bar_at, bar_first, bar_length; // which meter, and where in the bar

// How tunes begin, about as often as the ones it learned from: major or minor,
// the place of the meter among PLACES, its sixteenths, and where in the bar.
static const uint8_t OPENINGS[16][4] PROGMEM = {
    {MAJOR, 0, 16, 0},  {MAJOR, 0, 16, 0},  {MAJOR, 0, 16, 0},  {MAJOR, 0, 16, 0},
    {MAJOR, 0, 16, 12}, {MAJOR, 0, 16, 12}, {MAJOR, 0, 16, 12}, {MAJOR, 0, 16, 12},
    {MAJOR, 16, 12, 0}, {MAJOR, 16, 12, 8}, {MAJOR, 16, 12, 8}, {MAJOR, 28, 12, 10},
    {MINOR, 0, 16, 0},  {MINOR, 0, 16, 12}, {MINOR, 0, 16, 12}, {MINOR, 16, 12, 8}};

// The light on the board is on from when a note is heard to when the next is
// chosen: how long it thinks can be read off pin 13 with a scope.
static void think_of(uint8_t pitch, uint8_t length) {
    PORTB |= 1 << PB5;
    if (length < LENGTHS) bar_at = (bar_at + pgm_read_byte(&DURATION[length])) % bar_length;
    think(pitch, length, bar_first + bar_at);
}

static void open(const uint8_t *opening) {
    bar_first = pgm_read_byte(&opening[1]);
    bar_length = pgm_read_byte(&opening[2]);
    bar_at = pgm_read_byte(&opening[3]);
    seen = 0;
    for (uint8_t n = 0; n < SHOWN; n++) roll_of[n].length = 0;
    for (uint8_t n = 0; n < WIDTH; n++) trail[n] = 0;
    think_of(pgm_read_byte(&opening[0]), NONE);
}

// Puts a note on the display and the lights, with what it looked at for it.
static void show(uint8_t pitch, uint8_t length, uint8_t likely) {
    for (uint8_t age = 0; age < SHOWN; age++)
        roll_of[(uint8_t)(newest - age) % SHOWN].look = age < WINDOW ? look[age] : 0;
    newest = (newest + 1) % SHOWN;
    roll_of[newest].pitch = pitch;
    roll_of[newest].length = pgm_read_byte(&DURATION[length]);
    roll_of[newest].look = 0;
    draw_lights();
    draw_line(tune, pitch, likely);
    draw_roll();
}

static void read_knob(void) {
    ADCSRA |= 1 << ADSC;
    while (ADCSRA & 1 << ADSC);
    heat = 4 + ADC / 40; // from a quarter of the heat it learned with to 1.8 times
}

// Waits until a time, with an ear for the hands. Says what they did, if it
// changes what is played.
static uint8_t wait(uint16_t until, uint16_t quiet) {
    while ((int16_t)(clock() - until) < 0) {
        if ((int16_t)(clock() - quiet) >= 0) sound(REST);
        uint8_t did = tick();
        if (did == MORE) {
            learn(1);
            print(PSTR("more\r\n"));
        } else if (did == LESS) {
            learn(-1);
            print(PSTR("less\r\n"));
        } else if (did == FORGET) {
            for (uint8_t n = 0; n < WIDTH; n++) taste[n] = 0;
            print(PSTR("forgot\r\n"));
        } else if (did != NOTHING) {
            return did;
        }
    }
    return NOTHING;
}

// The person plays. Each note is as long as it was until the next one came.
// After a second and a half of silence, or at the key D, the tune is the
// model's to go on with.
static void listen(uint8_t key) {
    print(PSTR("listening\r\n"));
    open(OPENINGS[0]);
    PORTB &= ~(1 << PB5);
    while (key < PAUSE) {
        uint8_t pitch = pgm_read_byte(&WHITE[key]), length = 0;
        uint16_t from = clock(), up = from;
        sound(pitch);
        do {
            key = tick();
            if (key == MORE || key == LESS) key = NOTHING; // there is nothing of its own to judge
            if (held != NOTHING) up = clock();
            else sound(REST);
            if (key == NOTHING && clock() - up > 1500) key = GO_ON;
        } while (key == NOTHING);
        // The nearest length there is; the last note is a quarter.
        uint16_t sixteenths = key < PAUSE ? (clock() - from + SIXTEENTH / 2) / SIXTEENTH : 4;
        while (length < LENGTHS - 1 && pgm_read_byte(&DURATION[length + 1]) <= sixteenths) length++;
        sound(REST);
        if (key < PAUSE) sound(pgm_read_byte(&WHITE[key]));
        print(PSTR("you="));
        print_number(pitch + 57);
        put('/');
        print_number(pgm_read_byte(&DURATION[length]));
        print(PSTR("\r\n"));
        show(pitch, length, 100);
        think_of(pitch, length);
        PORTB &= ~(1 << PB5);
    }
}

static void tell(const char *name, uint8_t number) {
    print(name);
    print_number(number);
}

// Goes on with the tune until it ends or somebody wants something else, and
// says what.
static uint8_t compose(void) {
    uint16_t due = clock();
    for (uint8_t count = 0;; count++) {
        int8_t pull[WIDTH];
        for (uint8_t n = 0; n < WIDTH; n++) pull[n] = 0;
        read_knob();
        uint8_t pitch = choose(model.say, model.say_lift, PITCHES + 2, count < 12 ? END : NOTHING);
        uint8_t likely = chance;
        regret(model.say, PITCHES + 2, pitch, pull);
        // The length is chosen knowing the pitch.
        for (uint8_t n = 0; n < WIDTH; n++) x[n] = fit(x[n] + FLASH(model.pitch[pitch][n]));
        uint8_t length = choose(model.last, model.last_lift, LENGTHS, NOTHING);
        regret(model.last, LENGTHS, length, pull);
        PORTB &= ~(1 << PB5);

        // All that while the note before was sounding.
        uint8_t did = wait(due, due - 30);
        if (did != NOTHING) return did;
        if (pitch == END) return NOTHING;
        sound(pitch);
        due += pgm_read_byte(&DURATION[length]) * SIXTEENTH;
        tell(PSTR("pitch:"), pitch < PITCHES ? pitch + 57 : 0);
        tell(PSTR(",length:"), pgm_read_byte(&DURATION[length]));
        tell(PSTR(",chance:"), likely);
        tell(PSTR(",sure:"), chance);
        tell(PSTR(",heat:"), heat);
        print(PSTR("\r\n"));
        show(pitch, length, likely);
        PORTB |= 1 << PB5;
        remember(pull); // now that it was heard
        think_of(pitch, length);
    }
}

// Memory nobody wrote on since the start, between the variables and the stack.
extern uint8_t _end;
#define UNTOUCHED 0xc5

__attribute__((naked, used, section(".init3"))) static void paint(void) {
    __asm__ volatile("    ldi r30, lo8(_end)       \n"
                     "    ldi r31, hi8(_end)       \n"
                     "    ldi r24, 0xc5            \n"
                     "0:  st  Z+, r24              \n"
                     "    cpi r30, lo8(0x0900)     \n"
                     "    ldi r25, hi8(0x0900)     \n"
                     "    cpc r31, r25             \n"
                     "    brne 0b                  \n");
}

static uint16_t untouched(void) {
    const uint8_t *at = &_end;
    while (*at == UNTOUCHED) at++;
    return at - &_end;
}

int main(void) {
    DDRB = 1 << PB1 | 1 << PB5;                            // the buzzer and the light
    PORTB = 1 << PB0 | 1 << PB2 | 1 << PB3 | 1 << PB4;     // what is pressed pulls to ground
    DDRD = 1 << PD6;
    PORTD = 1 << PD7;
    PORTC = 1 << PC1 | 1 << PC2;
    ADMUX = 1 << REFS0;
    ADCSRA = 1 << ADEN | 7;
    TCCR0A = 0;
    TCCR0B = 1 << CS01 | 1 << CS00; // 1.024 ms around
    TIMSK0 = 1 << TOIE0;
    TCCR1B = 1 << WGM12 | 1 << CS11; // 2 MHz, up to OCR1A
    UBRR0 = 16;                      // 115200 baud
    UCSR0A = 1 << U2X0;
    UCSR0B = 1 << TXEN0 | 1 << RXEN0 | 1 << RXCIE0;
    TWBR = 12; // 400 kHz
    set_sleep_mode(SLEEP_MODE_IDLE);
    if (eeprom_read_byte(&kept[sizeof taste]) == WRITTEN)
        eeprom_read_block(taste, kept, sizeof taste);
    sei();
    while (clock() < 50) rest();
    wake_display();

    uint8_t did = TYPED;
    for (;;) {
        if (did < PAUSE) {
            listen(did);
        } else {
            print(PSTR("tune "));
            print_number(tune);
            print(PSTR("\r\n"));
            dice = tune * 40503U ^ 0x2b5d;
            if (!dice) dice = 1;
            for (uint8_t n = 0; n < 3; n++) roll();
            open(OPENINGS[roll() >> 12]);
        }
        did = compose();
        sound(REST);
        print(PSTR("free "));
        print_number(untouched());
        print(PSTR("\r\n"));
        if (did == PAUSE)
            while ((did = tick()) == NOTHING);
        if (did == NOTHING) did = wait(clock() + 1000, clock());
        if (did == NOTHING || did == ANOTHER) tune++;
    }
}

// ----------------------------------------------------------- the weights
//
// All that it learned, from here to the end. model/export.py writes it.

const struct Model model PROGMEM = {
/* pitch */ {
{17, -13, 2, -14, 6, 6, -4, -13, -6, 8, 15, 1, 21, 18, 7, -6, -7, 0, -1, 12, -9, 16, 12, 14, -17, -18, -18, 1, -9, -7, -6, 14},
{15, -12, 15, -9, -14, 12, 15, 13, 4, 14, -15, 15, 10, -6, 14, -14, -8, -14, -13, 14, -13, -12, 6, 15, -9, 0, -14, -5, 14, 4, -15, -8},
{5, 24, 6, 0, 8, -16, -8, -6, 8, 5, -3, 8, 6, 11, 14, -17, -12, -18, -3, 7, -9, 18, -15, 12, -1, 8, 2, 2, -13, -13, -11, 4},
{5, -6, -2, -15, 10, 7, 4, -4, 0, 8, 10, 4, 14, 17, -11, -3, 5, 8, -4, 6, -10, 16, 3, 2, -20, -13, -6, -2, 0, -12, 0, 3},
{20, 11, 5, 1, 13, 20, 2, 13, -17, -1, -11, 22, 19, -3, -10, -19, 3, -4, -4, 11, 7, -16, -4, -2, 1, -19, -2, 11, -11, -5, 15, 4},
{8, 6, -3, -15, -7, -13, 7, 1, -1, 7, 4, 6, 14, 7, -3, 5, -2, -3, -11, 10, -8, 8, -4, 6, -13, 0, 14, 0, -6, -4, -4, 11},
{25, -2, 7, -5, -11, -9, 12, 6, -1, 17, -8, 5, -5, -5, 1, -14, -1, -5, -8, 18, -10, -8, -8, -1, -4, -1, 19, 1, -4, 4, -10, -1},
{1, 10, -4, -2, 16, 6, 6, 12, 4, -5, -1, 10, 5, 7, -5, -4, -7, 0, -5, 5, 3, -9, -6, -7, -5, -1, 7, -4, 1, -4, 8, -12},
{9, -2, -2, -16, -12, -12, 3, 14, -1, -2, -3, -14, -3, 5, 6, -4, -2, 19, -12, 6, 1, -18, -9, 1, -11, 1, -1, -8, -1, 7, -5, 18},
{-7, 14, 3, -12, -1, 13, 2, 8, -2, 1, -7, -10, -6, -4, 8, -6, 3, 19, 4, -11, -3, -24, 3, 1, 0, 11, -8, -7, -6, -3, -4, 26},
{-10, 3, -3, -3, 3, 0, 10, 4, -5, 6, 1, -9, -7, 4, -10, 10, -5, -6, 1, 5, 11, -2, -5, -5, 0, -11, 26, 0, 12, 12, 1, -7},
{0, 15, 9, 4, -1, -8, -8, -9, -5, 10, -3, -12, 0, 11, 4, -12, -18, 0, -4, 5, 3, -16, -15, 1, 5, 16, -1, -9, -15, 0, -1, 4},
{-2, 16, 3, -2, 11, 17, 1, 0, 4, 3, 0, -31, -11, -6, 2, -6, 3, 15, 9, -9, -1, -7, -3, 1, -1, 6, -3, 0, 0, -2, 2, 1},
{-2, 8, 6, 4, -7, 7, 3, -15, -18, 9, -1, -21, -16, 5, -9, -13, -14, -20, 21, 27, 17, -23, 3, -1, 11, 1, 12, 6, 4, -2, 3, 6},
{-18, 3, 3, 4, -5, -8, -4, -23, -3, -3, 3, -27, -11, 8, 4, -6, -4, -11, 5, 5, -1, 0, -4, -6, 7, 14, 1, 0, -4, -5, -2, 3},
{5, 0, -3, 13, 9, 3, -1, -12, -3, 1, 3, -5, -1, -4, -4, -1, 15, 9, 11, -9, 6, 2, 0, 3, 4, -3, -6, 3, -2, -6, 4, -14},
{3, -20, 1, 19, -17, 8, 12, -16, -3, 1, -2, -10, -7, -11, 16, -2, 1, 22, 0, -12, 1, -4, 14, 1, 11, -7, -24, -6, -5, 3, -1, 6},
{-2, 2, -4, 10, -12, -3, 0, -6, 3, -7, 4, 1, -14, -3, 6, 4, 23, -9, 3, -1, 0, 14, 4, 7, 13, 17, 6, 5, -1, 3, 0, 5},
{14, -15, -13, -1, -15, -12, -2, 6, -11, -14, -1, -10, -10, -14, -12, 0, 15, 14, 12, -13, 12, -4, 14, -16, 7, -14, -15, -14, 15, -16, -4, 8},
{0, -14, 1, 9, -16, -11, 5, 1, -8, 0, 0, 3, -3, -11, -1, 4, 0, 13, 13, -18, 13, -9, 0, -8, 19, 0, -7, 3, -1, -1, 3, -14},
{30, -14, -2, -10, -24, -12, -6, 6, 11, -3, 2, 7, -24, -19, 13, -8, 2, 0, 12, 1, 0, 8, 15, 1, 12, 8, 1, 3, 0, 4, 3, 9},
{4, -12, 2, -22, -15, -4, -11, 12, 12, 10, -10, 20, 1, -17, 8, 11, -2, -11, -4, -11, -11, -5, 15, 18, -1, 7, 1, 5, -2, 9, -5, 10},
{11, -7, -1, -9, -5, -8, 3, 9, 0, -7, -4, 16, -3, -14, -2, 5, -13, -8, 10, -8, -5, 5, 8, -9, 15, -12, -7, 3, 0, 0, 9, -18},
{13, -12, -14, -13, 1, -10, 14, 14, -12, 11, -12, 15, 15, 2, 3, -12, -15, 9, 1, 12, -15, 15, 10, 14, -10, -15, -15, 14, -15, 14, 15, -14},
{-11, -19, -5, -19, -9, -27, -7, 16, -27, -4, -5, 18, 12, -10, -5, 4, 1, -7, -12, -6, -23, 4, 6, 11, -4, -8, -18, 3, -3, -3, 4, -12},
{10, 6, -8, -1, 0, -3, -4, 7, 5, 1, -2, 3, -7, -7, -5, 2, 8, -2, -11, -1, 4, 2, -10, 5, 3, 11, 18, 4, -5, 2, 11, -1},
{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
{-8, 4, -2, 4, 5, 2, -10, 3, 3, 3, -2, 10, 6, 5, -7, 4, 10, -9, 0, -1, 3, -1, 2, 8, -3, 2, 10, 11, 10, 0, -3, 6},
{-9, 10, 6, 2, 2, -15, -26, -5, 2, 4, 14, 6, 10, 10, 5, -2, -6, -5, -14, -6, -7, -13, -5, 11, 4, 13, -5, -5, 2, 7, 5, 6}},
/* length */ {
{3, -4, 7, 6, 4, 9, 1, 7, 2, -3, -1, -2, -20, -3, 0, 3, -5, 11, 2, -2, 4, 0, -13, -13, 5, 3, 6, 0, 0, 15, -5, -2},
{10, 2, -5, -1, 8, -2, 3, 2, -25, -3, -1, 3, -14, 1, 6, 9, 0, 6, 5, -5, -12, 5, -17, -11, 6, -5, 11, -1, 1, 6, -8, 0},
{-3, -5, 19, 10, 6, -1, -3, 11, 9, -9, 9, 8, 0, -4, -2, 3, -8, 12, -14, -6, 10, 9, -6, -13, 4, -13, -14, -17, 12, 14, -12, 8},
{0, 7, -2, -2, -10, 0, 9, -3, -2, 6, 3, -2, -6, -5, 1, -12, -3, 6, 2, 9, -4, 4, 2, 2, 1, 2, 0, 0, -1, 0, 10, -4},
{3, -4, -16, 3, -1, 4, 0, -1, -11, -4, -11, 5, -2, -13, -10, -8, 7, -9, 8, 7, 5, -8, 8, -23, 2, -8, 8, 5, 8, -16, 6, 11},
{-6, -9, 0, -8, 1, -8, 2, 0, 10, -6, 4, -10, 13, 9, -8, 11, 4, -13, -6, -9, 10, -10, 5, 13, -8, 10, -6, 4, -10, -7, 0, -5},
{-10, -1, -11, -6, 11, -1, -12, 9, 4, 4, -4, -2, 12, 22, -13, 18, 10, -1, 5, -22, 13, -13, 6, 14, -9, -2, 2, 12, 1, -9, -7, -6},
{7, -11, 4, -15, -6, 1, -8, 10, 16, 18, 2, -13, 9, 14, -13, 17, 10, 15, 2, -15, 9, -14, 7, 18, -14, -3, -7, 13, 16, -3, -5, -16},
{-11, 6, 0, 4, 5, -4, -19, 0, 3, 4, 4, 11, 9, 8, -3, 2, 5, -9, -5, -3, 1, -6, -1, 11, -2, 7, 7, 8, 9, 3, 0, 8}},
/* place */ {
{-8, -2, -1, 5, 10, -16, 13, 2, 5, 25, -5, -6, -3, -3, 5, 2, 6, 0, -7, -1, -12, -6, 3, -3, 0, 0, 2, -9, -8, 1, -4, 1},
{-7, -7, 6, 10, 17, 9, -9, 9, 6, -9, 3, 12, 1, 8, -9, 13, -1, 11, 1, 1, -3, 21, -4, -21, -1, -2, -1, 2, 7, 13, -8, -8},
{11, 4, -6, 3, -3, 3, -3, 0, -5, -11, 1, -6, 1, -9, 1, 0, -2, 3, 3, 0, 17, 5, -1, -13, 0, -13, 6, -6, 10, -4, 2, 9},
{-1, -15, 12, 14, 0, 0, -3, 6, 3, -10, 0, 10, 7, 5, -6, 7, -3, 12, -2, -7, 3, 10, -3, -13, -3, -6, -10, 2, 3, 10, -7, -15},
{-2, 3, -13, 2, 0, 0, 2, 2, -8, -2, -1, 1, -1, -1, 3, 1, -9, 12, 4, 5, 9, 3, -5, 8, 0, 10, -1, 6, -7, 3, 22, -7},
{-5, -9, 14, -4, -13, -11, -5, 8, 13, 11, 11, -4, 9, -13, -7, -14, 10, -12, -11, 12, 9, -8, 12, 13, -8, 9, -12, -11, -4, 8, 10, 8},
{5, 5, -1, 0, -3, 11, -6, 2, 0, -17, -2, 2, -2, -6, -2, -8, -10, 0, 6, 6, 9, 1, 3, -13, 2, -7, 3, -7, 8, -12, 15, 7},
{-1, -5, 19, 7, 10, -4, -5, 9, 10, -10, 1, 9, -3, -2, -9, 8, -4, 0, -3, -3, 3, 12, -5, -23, 4, -12, 5, -7, 14, 1, -14, 5},
{11, 2, 5, -9, -14, 2, 7, 0, -7, -1, 2, -2, -10, -1, -3, -2, 3, -11, -4, 0, 2, -7, -23, 5, 2, 5, 6, 8, 2, -2, -1, -9},
{-9, -16, 5, 8, 6, -8, -10, 12, 10, -6, -1, 6, -4, 1, -14, 11, 6, 1, 7, -2, 1, 15, 3, -15, 0, 6, 5, 11, 5, 16, 3, -15},
{1, -2, -7, -3, -4, 7, -11, 2, -20, -13, 4, 1, -1, -7, -4, -2, -4, -4, 7, -2, 12, -4, 4, -14, 3, -11, 3, -7, 13, 1, 3, 13},
{-6, -14, 18, 12, 2, 3, -5, 5, 6, -12, -11, 4, -10, -13, -6, 3, 4, 14, 2, -6, 3, 10, 2, -22, 5, -7, -10, -2, 5, -1, -13, 9},
{-1, 6, -34, -3, 2, 3, -4, -1, 6, 1, 11, 2, 8, 8, -2, 2, -1, 7, 13, -4, 2, -5, 7, 5, -1, -4, 0, 7, -1, 11, 23, -1},
{6, -7, 15, -14, -6, 6, 14, 15, -5, 13, -15, 13, -7, -12, 6, -13, -1, -12, -15, 14, -12, -15, 1, 14, -12, -6, -11, -11, 14, -9, -15, -7},
{4, -6, -10, -3, 5, -2, -5, -1, -14, -6, 2, 3, 4, -5, -8, -5, 9, -7, -9, -1, 8, 1, 8, -6, -3, -20, -4, -5, 17, -12, 7, 12},
{-8, -11, 13, 6, 4, 14, 6, 18, 14, -8, 4, 2, -5, -10, -7, 4, 6, 7, -2, -3, 11, 6, 14, -13, -3, -16, -3, -11, 11, 20, -17, 13},
{-7, 12, 7, -1, -10, -4, 3, 3, 8, 11, -10, -3, -11, -3, 6, -8, 3, 2, -6, 6, -11, 1, -1, 9, 2, 15, 0, -2, 13, -1, -4, -9},
{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
{0, 6, -21, 5, -4, 0, -9, -9, -12, -10, 7, -1, 1, -2, -4, 9, 1, -2, 11, 0, 4, 9, -3, -11, 4, -3, 12, 3, 11, -16, 2, 13},
{5, -4, 19, -1, -6, 8, 15, 2, 17, 5, 6, -11, -7, -10, 8, -10, 0, 12, -9, 5, -13, 16, -14, -10, 0, 1, -13, -16, -12, 14, -13, -12},
{10, 7, 0, -8, -6, 0, -1, -8, -13, 2, -10, 0, 3, 7, 6, -5, -4, -4, 10, 5, 5, -7, -6, 12, 0, 10, 11, 14, 2, -11, 2, -1},
{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
{9, 7, -18, 5, 7, 7, -5, -10, -14, -4, 1, 4, 4, 6, -2, 4, 0, 1, 10, 0, -3, -4, 1, -11, -1, -13, 6, -3, 5, -7, -7, 11},
{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
{-4, -10, -15, -3, -3, 6, 2, 2, -18, -1, 23, -2, 2, 7, -4, 3, -2, 6, 0, -2, 5, 7, 3, 3, -5, 0, -3, 7, -10, 17, 13, -3},
{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
{-22, -2, 2, -5, 18, -1, -4, -4, -10, -10, 16, 3, -5, 3, -1, 3, 8, -3, -14, -4, -7, 11, -6, -15, 3, -12, -11, -22, 10, -16, -5, 12},
{-5, -3, 15, 9, 6, -5, -7, 9, 14, -6, 8, 12, 4, -7, -9, 3, -4, -2, -6, -1, 10, 11, 2, -10, 6, -11, -3, -10, 10, 12, -8, -5},
{-5, 7, 0, -1, 5, -12, 3, 2, 9, 6, -1, -3, -9, -2, 3, -5, 8, 9, -2, 0, -14, 2, 0, -5, 4, 9, 3, 0, -1, -13, 2, -8},
{0, 8, 17, 10, -4, 8, -14, 13, 9, -17, 20, 18, 7, 11, 14, -2, -21, 21, -10, -12, 17, 15, 2, 16, -3, -7, -19, -20, 13, 24, 3, 14},
{7, 3, -12, 3, 6, 3, -9, -6, -21, -10, 7, -1, 10, 6, -1, 14, -5, 11, 4, -11, 8, 10, -11, -4, 0, -8, 2, -1, -1, -9, 1, -1},
{-2, -3, 13, 5, 14, 2, -9, 8, 6, -6, 11, 0, 1, 11, -1, 12, 5, 18, -10, -14, -2, 12, -13, -5, -6, -10, -7, -8, 9, 16, -14, 10},
{9, 3, 0, -10, -4, 4, -9, -6, -10, -5, 0, 1, -1, -1, 2, -1, -8, -6, 7, -10, 4, -8, -12, -1, 4, 4, 2, 1, 1, -12, 2, 10},
{10, 0, 21, 20, -9, 13, 5, 9, 6, -14, 1, 8, -11, -6, 12, -12, 8, 21, -14, 3, 15, 14, -2, 9, -7, -8, -14, -18, 13, 17, -16, 16},
{-5, -4, -3, -3, -7, -4, 3, 1, 3, 4, -4, 3, 5, 2, -9, -17, 0, -1, 1, 13, -1, -5, 12, -1, -5, 9, -4, 6, -9, -12, 11, -1},
{-4, -15, 16, -3, -16, -3, 7, 12, 16, 12, 14, 1, 12, -14, -9, -15, -3, -12, -14, 14, 6, 6, 12, 6, -12, -4, -14, -11, -5, 13, 0, 5},
{-5, -13, -7, 0, -4, 7, -7, -5, -14, -4, 22, -4, 16, 4, -12, 1, 6, -13, 4, 1, 9, 4, 3, 0, -9, -4, 1, 11, -3, 0, 9, 1},
{-2, -5, 20, -2, 10, -2, 1, 12, 15, -14, 8, 3, 1, 13, 8, 9, -17, 13, -10, -7, 10, 2, -3, -14, -1, -13, -10, -16, 10, 17, -18, 4},
{14, 8, -3, -3, 11, 2, -21, 1, 4, -10, -2, -1, -5, 1, 0, 6, -3, 8, 10, -10, 2, 9, -3, -15, 6, -3, 2, 0, 8, -12, -2, 7},
{-4, -11, 24, 6, -1, -8, -2, 4, 11, -6, -3, 7, 3, -2, 0, 3, -16, 5, -16, -5, 4, 11, -7, -12, 3, -4, -11, -17, 3, -1, -18, -3}},
/* layer */ {
{/* ask */ {
{-3, 6, 17, -10, -7, -5, 3, 1, 14, 5, -23, -7, -6, -5, 9, -5, 7, -6, -14, 1, -7, -8, -8, 17, -2, 16, -1, -2, 2, -9, -5, -4},
{0, 9, 14, -20, -18, -6, 10, 8, 10, 7, -11, -7, -10, -6, 2, -4, -2, -8, -15, 3, 2, -10, -16, 22, 0, 18, 8, 4, 5, 3, 2, -14},
{-15, -7, 9, 17, 21, -6, -10, -15, 14, 4, -28, -2, 9, 3, 15, -2, 22, -3, -9, -4, -24, -1, 18, -4, -9, 2, -21, -15, -10, -25, -20, 17},
{7, -15, -17, 4, 11, 5, -7, 1, -10, -10, 26, 11, 12, 11, -17, 13, -1, -3, 9, -4, 7, 11, 9, -16, -5, -20, 1, 3, -2, 3, 0, 9},
{12, 1, -3, -4, 12, 20, -18, -7, -13, -18, 3, -2, -2, -1, -3, 11, -2, -12, 13, -11, 9, 5, -6, -18, 3, -12, 11, 2, 7, -11, -5, 20},
{0, 17, 15, 0, -1, -23, 18, 5, 15, 24, -27, -16, -18, -5, 18, -13, 3, 10, -14, 17, -14, -20, -17, 1, -1, 23, 12, -11, 2, -12, -11, -3},
{15, 1, 12, -4, 14, 9, -21, -3, -5, -17, -22, 5, -4, -2, 7, 16, -11, -20, 6, -10, 6, -8, -12, -22, 8, -9, 16, -9, 19, -16, -21, 24},
{-16, -7, 17, 14, -4, -13, 2, 3, 25, 12, -24, 14, 13, 5, 6, -1, 8, -12, -21, 16, -14, 1, 14, 15, -8, 13, -9, -8, 1, -1, -13, -6}},
/* label */ {
{-3, 3, -12, 6, 2, 0, -11, 3, -6, -3, -17, 7, 9, 9, -7, 3, 12, -13, 3, -5, 14, -21, 7, 13, -6, 10, 11, 20, 0, -12, 4, 4},
{1, -12, -6, 0, -3, -14, -8, -3, -13, -4, -17, 7, 10, 3, -7, 1, 9, -16, -3, -4, 12, -17, 6, 8, -5, 6, 0, 15, 0, -24, 0, 12},
{-6, 25, -12, 6, 8, 24, -4, 13, 13, -3, 3, -2, -2, 16, -3, 5, -2, 10, 18, -3, 3, -6, 1, 9, -4, 5, 12, 11, 1, 21, 14, -18},
{3, -4, 8, -3, 3, 11, 7, 3, 6, -3, 13, -3, -5, -7, 1, -1, -9, 12, -2, 2, -11, 20, -3, -19, 3, -18, -9, -18, 8, 12, -3, -5},
{-16, -25, 9, -16, -1, -12, 10, 10, -3, 13, 18, -10, 13, 5, -10, 1, 9, -4, -26, -2, -7, 3, 6, 11, -22, -4, -21, -4, -15, 5, 0, -14},
{11, 12, -27, 12, -7, 20, -12, -22, -6, -7, 4, 5, 13, 3, -6, 0, -11, -9, 30, 1, 19, -16, 2, 3, 4, 4, 16, 22, -4, -4, 14, 8},
{-4, -26, -7, -11, -2, 2, 13, -2, -11, 5, 17, -9, 15, 2, -10, 4, -3, -1, -4, -2, 4, 5, 4, 7, -21, -6, -16, 3, -24, 3, 4, -16},
{9, 9, -3, 14, 1, 18, 14, -15, 2, -4, -16, -15, -6, -11, 10, -2, -22, 13, 26, 3, 17, 3, -1, -7, 9, 2, 8, 2, -14, -8, 4, -5}},
/* tell */ {
{-2, -7, 6, 10, 4, -1, -1, 7, -1, -4, -4, 2, -5, -9, -8, 13, 7, 3, 4, -15, 20, 1, -5, -5, 10, -6, -2, 0, 10, 4, -5, -11},
{-2, 3, -7, 6, 13, 1, -4, 1, -6, 3, -5, 6, -1, 0, -11, 7, 17, 3, 12, -9, -2, 1, 3, -3, 3, -14, 5, 5, 23, -5, -1, 0},
{0, 1, 1, 6, -10, -5, -5, -1, 1, -5, -4, -3, -5, -13, 10, 0, -3, 6, 10, -17, 6, -5, 0, 1, 19, 9, -7, -1, -3, 3, 3, -9},
{10, 6, -1, -7, -16, 2, 9, -11, 2, 2, -8, -8, -8, -5, 7, -21, -6, 4, 11, 14, -11, 3, 3, 1, 0, 3, -1, 0, -2, -12, 3, -2},
{4, 1, 2, 0, 3, -3, -1, -2, -2, -1, 5, -6, -3, 5, 13, 13, -2, 14, -1, -17, -7, 3, -12, 7, 4, 10, -3, 1, -13, 9, -2, -15},
{3, -2, 3, -5, -11, 7, 13, 6, -1, 0, -7, -3, -8, -19, -5, -18, 1, -2, 2, 16, 2, 5, 8, -7, 1, -5, -2, -3, -1, -11, 3, -2},
{6, 0, -3, 1, 14, 0, 7, 7, -5, -1, -1, 7, -3, 6, -2, 22, 0, 6, 2, -7, -2, 8, -12, -7, 0, -11, 7, 0, 5, 6, -6, -9},
{-6, -1, 0, -4, -15, -2, -3, -5, 3, 3, 5, 1, 5, -3, -4, -18, 2, -10, -2, 10, 4, -4, 11, 10, -1, 10, -5, 5, -3, -1, 8, 2}},
/* join */ {
{-8, -13, 0, 7, 5, -3, -5, -3},
{-18, -4, -11, 1, 10, -18, 3, -1},
{5, -1, -2, -18, -3, 9, -11, 1},
{1, -1, 6, 0, 0, -4, -3, -5},
{0, -5, -5, 2, -8, 0, -5, 2},
{4, -6, -3, 3, -9, 1, -4, 4},
{1, 3, -4, 4, -18, 11, -11, 11},
{2, 7, -6, -2, -8, 4, 4, 0},
{12, 5, 8, -14, 11, 9, -4, -1},
{-1, 9, -1, -2, -11, 10, -17, 15},
{-11, -17, 2, 9, 12, -15, 11, -8},
{-3, 5, -1, 1, 0, -1, -5, 2},
{-2, -5, -9, -1, -1, 5, 5, -5},
{-2, -18, -7, -3, 6, 0, -4, 5},
{-12, -17, 10, 9, 17, -14, -18, 11},
{14, -9, 7, -11, 13, 4, 9, -1},
{8, 14, 2, -4, 0, 7, -2, 3},
{-1, 0, -2, 6, -11, 0, 8, -9},
{10, -4, 21, 6, 5, -1, -7, 10},
{-9, 7, -16, 5, -21, 4, -10, 4},
{-6, -19, -1, 7, 8, -8, 15, -12},
{1, 9, 1, 1, 5, 1, 3, -7},
{15, 6, 19, 2, 3, 13, -2, 0},
{-6, -23, -1, -3, 10, -2, -18, 19},
{-1, -1, 13, 2, 10, -8, -3, 1},
{5, 9, -2, -15, -5, -1, -8, 10},
{-2, 21, -11, -3, -10, -1, 3, 3},
{9, 5, 0, 0, -16, 8, -7, 9},
{0, 2, -2, -8, 13, -4, 13, -9},
{-3, -9, 2, 5, -4, -9, -12, 11},
{-4, -1, 3, 18, -5, -9, 12, -5},
{-13, 0, -7, 0, 15, -14, 12, -8}},
/* near */ {
{3, -16, -9, -3, -7, -14, -10, -2, 5, -16, -8, -12, -3, 8, 11, 20, 15, 4, 7, -11, 9, 2, -5, 10, -3, 3, 17, 7, 6, 0, -3, 19},
{-1, -11, -7, -15, -11, -9, 0, 11, 2, -5, -5, -8, -3, 2, 9, 24, 7, -3, 5, 1, -1, -4, 1, 10, 1, -14, -21, 5, -10, -6, 6, 15}},
/* up */ {
{8, 2, 3, -16, -11, 2, -1, 21, 4, 0, -3, -4, -5, -13, -4, -2, 10, 5, -12, 1, -10, -2, -7, -4, -11, 4, 5, -2, 7, 0, -5, 15},
{-1, -5, 0, -5, 9, 10, 2, 4, -1, 2, -7, 2, 4, 5, -14, -1, 7, 3, -3, 6, -6, 5, -2, -4, -14, 2, 7, 14, -2, -7, -1, -6},
{4, 0, 4, -4, -8, 1, -2, -12, -8, -2, 8, -1, 1, 19, 6, 2, -1, -15, -1, 1, 4, -8, -9, 10, 1, 0, -2, 3, 3, 6, -9, 8},
{6, 1, -1, -6, -3, 5, 2, -4, -2, 2, 5, 5, 5, 15, 9, -4, -8, -4, 1, 6, 1, -3, -2, 10, -5, -3, -2, 3, -1, 9, -1, 6},
{6, -5, 11, 0, -13, 6, 3, -10, 5, -3, 1, -3, -3, -3, -3, -7, 6, -13, -2, 8, 7, 2, 0, 8, 2, 8, -3, 7, 0, -6, 1, -4},
{-15, -2, 1, 2, 2, 1, 4, 7, 3, 1, -1, -3, -4, -3, -15, -1, -3, -4, -8, 11, 4, 3, -1, -10, -4, 0, 17, 1, 4, 8, 2, -1},
{7, 6, -4, -8, -3, 0, -5, 10, 0, -2, -3, 15, -2, -5, 1, -4, 6, -1, -6, 6, -11, 11, -5, -2, -3, 5, 9, 4, 8, -3, 1, 12},
{-8, -6, 9, -5, 12, -2, -4, 7, 4, -1, -13, -2, 0, 7, -1, 10, 4, -2, 0, -9, -9, -9, -5, -3, -2, 11, 1, 4, -4, -8, -21, -1},
{3, 4, 8, 3, 4, 7, 5, 17, -2, 1, -7, -2, -8, -11, 7, -6, -1, 9, -3, -3, -4, -14, -8, -7, 5, -3, 0, -14, 4, 15, -3, 0},
{8, 1, 2, -9, -1, -1, 3, 4, -6, -1, 2, 4, 5, 10, 4, -4, -15, -3, -8, 8, 4, 1, -5, 2, -8, -4, 1, -7, -5, 0, -1, 6},
{3, 4, -5, 5, -1, 2, 0, -12, -14, -1, 8, -9, -3, -1, 0, -4, -3, 6, 2, 0, 6, -5, -7, -5, 3, -4, 1, -4, 1, -4, 4, 4},
{-3, -3, 3, -5, 4, -6, 11, 0, -7, 3, -4, -1, -2, 2, -9, -7, -17, -11, -9, 17, 0, 2, -6, -14, -5, -7, 12, -5, -6, -2, 3, -5},
{3, -4, 12, 9, -1, -8, 3, 2, 6, -2, -10, 8, -4, 0, 5, 4, 0, -12, -3, 2, -4, 0, -6, 1, 8, 10, 0, 3, -7, 4, -7, -11},
{-8, -3, -12, -2, -2, -5, 2, 3, 8, 0, 5, -1, 1, 1, 9, 1, -4, -2, -2, 5, 1, 2, 18, 4, -1, -1, -3, -6, -7, 13, 8, 7},
{3, 8, 1, 3, 13, 6, 0, -9, -10, -3, 7, -7, -4, 8, 7, -1, -6, -2, -3, 3, 3, 3, -12, 3, 0, 0, 1, -10, -3, 1, 1, 2},
{13, -5, 4, -10, -6, 1, 3, 13, -3, -3, -9, 13, 2, -1, 2, -1, -13, 1, 0, 5, 0, -2, -3, -1, -3, -2, -1, 2, 0, 3, -2, -3},
{-1, 5, -5, 4, -1, 1, 0, -11, -13, -1, 6, -10, -3, -1, 0, -2, -4, 4, 1, 0, 7, -6, -6, -4, 3, -4, 2, -7, 3, -3, 4, 4},
{5, 2, 2, 1, -5, -8, 4, -10, -5, 3, -1, -3, -7, 3, 8, 3, 3, -16, -3, 8, -9, 13, -6, 0, 3, -4, 9, -5, 1, 8, -14, 9},
{16, -1, 3, 0, -13, -8, 1, 10, 1, 1, -11, 2, -10, -18, 12, 0, 4, 10, 2, -3, -3, 3, -1, -3, 7, 4, 2, -4, 7, 9, -4, 8},
{2, 6, -1, -11, -4, 2, -5, 2, -7, -7, 3, 16, 9, 0, -4, -6, -5, 2, -4, 6, -7, 23, -5, 1, -6, 3, 2, 7, 2, -15, 2, 5},
{-5, 2, 14, 1, -3, -8, 3, 2, 22, 5, -5, -2, 0, -8, -1, -1, 7, -3, -12, 0, -5, -1, 3, 3, 0, 4, 1, -5, -5, -1, -8, 0},
{1, -5, -4, -12, -4, -10, 2, 10, -12, -5, 3, 4, 7, -3, -4, 11, -8, 1, -7, 4, 2, 9, -3, -3, -9, -13, 4, -4, 1, 3, 0, 6},
{-6, 5, 9, 15, -5, -2, 1, -4, 3, 5, -7, 2, 0, -11, -10, -12, -1, 4, -7, 8, -2, 0, -1, -5, 0, 7, 4, -1, 1, -7, 3, -3},
{-1, 1, 5, 11, -1, 7, 3, 0, -9, -1, -7, -3, -11, -15, -3, -8, 7, 4, -3, 5, -3, 0, -6, -8, 6, 7, 5, 1, 1, 2, -1, -3},
{-3, -1, -1, -1, -15, -1, 1, -6, -6, -7, 3, -5, -1, 4, -2, 5, -4, -5, 1, 0, 14, -12, -6, 4, 7, 5, 2, 8, 3, 4, 2, 0},
{-4, 1, 1, -4, -9, -9, -8, -1, 1, -14, 3, 2, 2, -3, -7, 5, -5, -4, -6, -1, 2, 12, -1, -4, 1, -2, 1, -6, 13, -3, 1, 5},
{8, 0, -1, 1, 5, 0, 5, 1, -13, 4, -3, 0, 0, -8, -1, -9, 4, 13, -5, 1, -9, -7, -10, -8, -3, -11, -1, -10, -4, -5, 0, 2},
{1, -2, 6, 10, 1, 8, -12, 3, 0, -20, 6, -2, 0, 0, -2, 7, 0, 6, -7, -3, 20, 15, -4, -5, -1, -13, -2, -24, 19, 0, -8, 19},
{-14, -7, -3, 2, 3, -1, 1, 12, 2, -2, -2, 0, 10, 2, -8, 7, -4, 2, 0, 0, 16, -8, 9, 0, -4, -3, -1, 3, -1, 6, 6, -5},
{12, 0, 2, -10, -3, 0, 2, 22, -8, 0, -5, 4, 1, -1, 0, 0, -9, 8, -9, 3, 1, -5, -9, -3, -8, -4, 3, -5, 1, 4, -3, 3},
{3, 0, -3, -4, 3, 15, -1, -5, 4, 2, 6, 2, 8, 5, 2, -6, -1, 1, 3, 4, 5, 2, 10, 9, -8, -8, -10, 4, 2, 5, 5, 0},
{3, 2, 5, -10, -2, 3, 4, 25, -3, 0, -4, -5, -3, -1, -5, 2, -3, 7, -15, 4, 5, -7, -8, -3, -10, 1, 5, -6, 5, 6, -4, 4},
{8, 1, 0, 6, 4, -10, 4, -8, -7, 5, 6, 11, -3, -1, 6, 0, -7, -16, 2, -1, -3, 0, -5, -2, 13, -15, 1, -9, -2, 5, -1, -6},
{1, 5, 2, -4, 0, -7, -2, -4, -2, 2, -1, 0, -6, 5, 12, 5, 7, -12, -5, -1, -17, 4, -7, 3, 2, 6, 5, -4, 0, 9, -19, 14},
{5, -1, 1, -8, -3, -4, -5, 12, -4, -9, -8, 29, 1, -6, 1, -2, -10, -6, 2, -3, -4, 3, -4, -1, 4, 1, -5, 2, 9, -4, 2, -6},
{5, 3, -9, 2, -3, -4, -4, -4, -8, -7, 9, 18, 5, -4, -3, -1, 4, 3, -1, -3, 6, 8, 0, 0, 2, -6, -3, -1, 0, -11, 8, 2},
{17, -5, 3, 7, -8, 0, 0, 3, -3, -5, 4, 3, -8, -12, 9, 2, 8, 5, 2, -10, 1, 9, -3, 4, 11, 6, -14, 5, -6, 8, -1, -1},
{4, -8, 2, -11, 2, 4, -3, -4, 5, -4, -3, -12, 1, 7, -3, 9, 4, -1, 9, -14, 5, -13, 0, 0, -3, -1, -8, 5, 3, -16, -8, -4},
{2, 7, 9, -3, 2, 4, -5, 4, 2, -4, 3, 1, 2, 9, 0, -5, -13, -5, -13, 1, 10, -12, -10, 5, -3, 6, 0, -7, 8, 2, -1, 4},
{5, -4, -7, -7, -2, -7, -8, 10, -7, -11, 0, 22, 6, 1, 6, 6, -12, -3, 6, -5, 6, -9, 4, 3, 4, -8, -5, 5, 0, 9, 3, -1},
{8, -7, -3, -4, -2, 5, -2, -8, 1, 1, 6, -3, 6, 2, 6, -5, -3, 6, 6, 1, 5, 3, 15, 6, -6, -10, -24, 3, -6, 1, 6, 4},
{-2, -4, -3, 5, -10, 4, -1, -2, -4, -5, 1, -3, -10, -7, -2, 4, 3, 1, 8, -1, 3, 6, 3, -4, 11, 5, 3, 11, 4, 8, 0, -1},
{-1, -1, 3, 10, 8, 5, -5, 7, -1, -7, 3, -5, 2, -1, -2, 11, -4, 10, -4, -6, 11, 8, -1, -6, -2, -18, -3, -21, 12, 4, -7, 15},
{7, 0, 2, -14, -2, -1, 0, 7, -8, -1, -1, 6, 6, 8, -1, -2, -6, 2, -6, 7, -4, 4, -8, -1, -12, -1, 2, 3, -2, -5, -3, 7},
{5, -2, 1, 6, 14, 15, 9, 3, -8, 4, -5, 8, -3, -4, 1, -11, 0, 4, 2, 7, -7, 1, -4, -4, 0, -4, 0, 5, -10, 3, 2, -11},
{6, 6, 1, 10, 5, -5, 0, -7, -3, 3, 11, 6, 1, -4, 4, 1, -4, -3, -2, -8, 4, -1, -6, -3, 7, -20, -1, -20, 6, 1, -1, 2},
{-6, -12, -2, 1, 1, 2, -2, 6, 16, -1, 0, -5, 9, 4, -20, 15, 10, -6, 0, -5, 12, -4, 10, -3, -9, -5, 5, 10, 5, -5, 1, -7},
{-6, 4, 6, -6, -4, -3, -2, -5, -7, 5, -1, -13, -2, 3, 4, -7, -12, 4, -2, 1, -2, -14, -5, 2, -1, 3, -4, -7, -2, 2, -2, 10},
{-8, 1, 11, -3, 3, -7, 0, 7, 19, 3, -11, 0, 6, 2, 2, 1, 3, 1, -10, -3, -5, -7, 11, 8, -6, 7, -10, -6, -7, -9, -14, 5},
{-4, -5, 13, 4, 1, -5, 0, 6, 19, 1, -7, 2, 0, -3, -3, 7, 11, -8, -8, -3, -3, 1, 1, 2, 0, 6, 2, 1, -1, 4, -16, -1},
{10, 4, 0, 5, -4, -3, -3, -16, -6, -6, 15, -5, -1, 3, 12, -2, 1, 0, -1, -4, 1, 6, -9, 6, 5, 2, -12, -7, -9, -1, 1, 10},
{2, -1, 0, 6, 4, 6, 5, -3, -14, 3, -9, 6, -9, -10, -1, -13, -2, 5, 2, 11, -13, 7, -6, -12, 5, -1, 4, 7, -4, -5, 1, -10},
{-6, 5, 5, 2, 0, -4, -12, 4, 17, -6, 5, -1, 8, 6, 2, -6, -15, 9, -3, -6, 8, -4, 3, 3, -2, 6, -19, -12, 2, -1, 2, 3},
{2, -1, -1, -7, 5, 15, -6, -6, 10, -3, 0, -7, 9, 7, -10, 2, 8, 3, 3, -4, 5, 0, 8, 2, -10, -2, -6, 6, 4, -21, 1, -2},
{-1, 3, -1, -1, -7, -7, -13, -3, -2, -17, 3, 6, 2, -3, -3, 1, -6, -4, -3, -1, 4, 9, -1, -3, 4, -6, 0, -8, 15, -5, 2, 6},
{-5, -3, 2, 10, -5, 3, 1, -5, -11, -1, -5, -3, -11, -13, -7, -5, 3, 3, 2, 4, -2, 0, -1, -12, 9, 2, 4, 1, 4, 0, 0, -4},
{9, 3, -1, -1, -5, -1, -10, -5, 0, -20, 8, 9, 9, 3, -8, 5, 6, -6, -5, -5, 10, 8, -6, 4, -1, -1, -3, 2, 3, -15, 2, 3},
{-5, 11, -1, -2, 9, 2, -3, 4, 1, 0, 5, -3, 0, 6, 5, -2, -14, 2, -5, 1, 7, -8, -8, 2, -2, 0, 1, -16, 4, 10, 2, 10},
{2, -11, 2, -10, 5, -1, -2, -1, 6, -2, -4, -11, 4, 7, -4, 12, 5, -2, 5, -14, 4, -13, 1, -1, -5, -2, -6, 3, 0, -15, -10, -4},
{12, -19, 4, -3, -11, -6, 2, 8, 0, -1, -3, 8, -2, -10, -3, 11, 4, -4, 1, -9, 1, 3, 3, 0, 4, 0, -5, 4, -3, -1, -2, -3},
{-5, 3, 2, 7, -1, 7, -4, -7, -7, -7, 2, -8, -4, 3, -3, 1, -1, -2, -1, 2, 9, -5, -8, 1, 2, 7, 4, 4, 5, 4, 1, 2},
{8, 3, 6, -6, 3, 6, -2, 3, -7, 0, -7, 4, 0, 12, -3, -4, -2, -7, -6, 8, 3, -12, -12, 3, -6, 7, 8, 10, 4, -2, -5, -1},
{-2, 4, 3, -3, 1, -8, -2, -5, -3, 1, -2, 0, -6, 8, 12, 5, 6, -12, -5, -2, -17, 2, -8, 3, 3, 8, 4, -3, -2, 7, -19, 14},
{9, -18, 4, -4, -2, -5, 3, 11, -5, 2, -21, 13, -2, -9, -1, 1, -7, 4, 5, -1, -4, -11, 2, -7, 4, -5, -3, 4, -4, 3, -2, -8}},
/* lift */ {4, 14, 6, 7, 4, 9, 7, 11, 3, 7, 7, 3, 8, 9, 6, 8, 7, 2, 1, 9, 8, 6, 4, 8, 5, 8, 4, 6, 5, 5, 11, 5, 7, 7, 6, 8, 7, 12, 12, 6, 9, 12, 7, 10, 4, 6, 12, 4, 8, 11, 6, 14, 12, 18, 7, 7, 12, 11, 15, 9, 8, 8, 8, 7},
/* down */ {
{3, -1, 5, 4, 5, -7, 2, -6, 3, 4, -1, -4, 5, -3, 0, 8, -2, 0, 12, 0, 0, -1, -2, -2, -1, -3, 3, -3, -10, 4, 3, 0, 5, -7, 3, 2, 2, 0, 2, 2, 7, -4, 0, 2, 2, 10, -5, -5, -6, 2, 3, 0, -1, 1, -2, -4, 4, -3, -1, 4, -4, 2, -8, 3},
{-9, -3, 5, 3, -3, -1, 0, -4, 0, 6, 5, 1, -6, 0, 13, -7, 6, 6, -7, 0, -2, -6, 3, 1, 1, -4, 2, -1, -4, -2, -1, 2, 4, 7, -4, -1, -4, -4, 12, -5, -5, -2, -5, 0, 4, 4, -7, 12, 0, -5, 5, 1, 9, -1, 4, -2, 2, 17, -5, -10, 5, 6, 7, -11},
{1, 1, 3, -1, 5, 0, -1, 1, 3, 0, -4, -1, 3, -12, -2, 2, -4, -1, 1, -3, 1, -5, 3, 2, -1, 5, -3, 8, -6, 0, -4, 2, 0, -2, -7, -12, 0, 0, 5, -10, -3, -1, 7, 0, 2, -2, -1, 1, 2, 3, -1, 0, 6, -1, -1, 0, -4, -2, -1, 2, 0, 4, -2, 6},
{-17, -1, -5, -6, 6, 3, -9, -3, 0, -10, 1, 2, 8, -1, 3, -13, 1, 2, -4, -12, 1, -13, 6, 4, 0, -1, -1, 8, -1, -12, -1, -9, 3, 1, -12, 0, 5, -6, 0, -7, -2, 3, 8, -10, 4, 7, 2, -2, 2, 3, 3, 2, 3, -3, 0, 4, 4, 1, -4, 1, 4, -5, 1, -2},
{-12, 3, -7, -2, -1, -2, -1, 7, 6, 0, 1, 0, 6, 0, 5, -5, 0, -5, -13, 2, 0, -3, -6, 0, -7, -7, 2, 6, -1, 1, 5, -1, 4, -3, -6, -3, -6, 1, 3, -14, 0, -3, 11, 0, 9, 6, -3, -1, 9, 4, -3, 1, 5, 5, -2, -2, -2, 7, 3, -12, 0, 0, -1, -12},
{0, 2, 2, 2, 9, -2, 1, 2, 13, 0, 0, -5, 1, -2, 2, -1, 0, -15, -2, 0, -7, -2, -5, 3, 0, -6, 3, 3, -5, 3, 6, 1, -5, -7, -6, -3, -1, 2, 0, -9, 2, 1, 8, 0, 6, 0, -1, 0, -3, -2, -3, 1, -10, 4, -4, 0, 0, 2, 1, -8, 2, 3, -6, -8},
{1, 2, 0, 0, 6, 2, -4, 3, 6, 3, 1, 4, 3, 2, -2, 5, 1, -14, -4, -5, 1, 2, 0, 3, 3, -8, 7, -9, -5, 6, 0, 5, 1, -8, -5, -1, -1, 0, -1, 1, -2, 1, -2, 2, 9, 3, -3, -2, 4, 1, -6, 4, -13, -2, -10, 2, -5, -3, 0, -1, -1, 3, -7, 6},
{15, 2, -6, 1, -8, 4, 6, 2, 6, 0, -5, -4, -3, 3, -5, 10, -4, -9, 8, -1, 2, 6, -1, -1, 1, 2, -1, 2, 8, 9, 1, 12, -4, -5, 13, -3, -2, -2, 2, 11, -1, -2, 3, 2, 1, -2, 1, -5, 0, 3, -10, -2, 2, -2, 1, -3, -6, 1, 0, 1, -3, 1, -5, 7},
{3, -2, -11, -4, 2, 3, 0, 8, 0, -6, -9, -6, 8, 3, -11, 0, -8, 6, 7, -6, 10, -6, 0, -5, -8, 3, -19, 7, 5, -7, 4, 0, -6, 6, 5, -5, 0, 4, 0, 2, 2, 0, 8, -7, -13, -6, 9, -3, 10, 13, -8, -8, 16, 4, 2, -3, -4, 1, 4, 5, -6, -7, 6, -2},
{5, 4, 2, 7, -7, 2, 4, 13, -3, 2, 0, 2, 2, 4, -2, 2, -1, 3, 4, -2, 7, -5, -1, -2, -5, -12, -2, -23, 4, -1, 2, -1, 0, 6, -2, -4, -1, -1, -1, -3, 2, -1, -19, 3, 2, -9, 1, 2, 15, 10, -1, 2, 1, -1, -12, -1, -11, 0, 0, 0, -3, 5, 7, 9},
{-7, -2, 11, 7, -5, -2, -1, -3, -1, 3, 1, -2, -2, 5, 7, -7, 2, 5, 0, 5, -5, -4, -3, -3, 5, 6, 0, 12, 4, -5, 9, -3, 2, 0, -6, 6, 4, 0, 5, -3, 11, -1, 6, 1, -7, 8, 3, -2, -7, -4, 14, -4, 14, 5, 9, -3, 16, 5, 0, -1, 4, -2, 0, -9},
{-5, 0, -2, 6, -3, -1, 6, -1, -5, 3, -8, 0, 6, 0, -5, 8, -8, -2, 3, 9, 3, 0, -1, -3, -3, 3, -4, -2, 0, -1, 4, -6, 7, -1, 18, 6, 2, -9, 2, 10, -2, -4, -1, 2, 6, 8, -4, -15, 2, 6, -6, 1, 1, -5, 5, -4, 2, -5, -6, 4, -6, 1, -1, 8},
{1, 4, 0, 4, -5, -2, 3, 4, -8, 7, -6, 3, 3, -2, -3, 5, -6, 2, -13, 10, 1, 7, -8, -14, -4, 2, -3, 0, 2, 6, 3, 3, -3, -3, 4, 1, -18, 3, 3, -3, 3, -14, -1, 7, -1, -3, 3, -2, 5, 4, -11, -7, 8, 6, 1, -15, 6, 1, 4, -2, -6, 4, -3, -5},
{-3, 0, 10, 6, -5, -2, -4, 7, -2, 10, 0, 4, -1, 1, 4, 2, 0, 4, -11, 6, -5, 3, -10, -7, 2, 1, -5, 1, 2, 5, 1, 5, 1, 0, -10, -4, -7, 7, 9, -8, 2, -3, -2, 7, -4, -5, 1, 6, 4, -2, 0, -5, 13, 4, -1, -5, 1, 5, 6, -4, 2, 6, 1, -5},
{-7, -11, 4, 3, 0, -7, -5, -7, 5, -2, 4, -5, 2, 4, 4, -1, 4, 6, 8, -9, 2, -5, 0, 1, 0, -5, 1, -1, -9, -5, -1, -7, 10, 7, 4, 3, 9, -8, 0, 7, 1, 2, -1, -7, 1, 11, -14, 4, 3, -1, 11, 1, 6, -10, 1, 1, -2, 3, -9, 2, 0, -5, 6, 3},
{0, 0, 1, -3, -2, -1, -4, 8, -3, -7, -7, -8, 3, 3, -7, 0, -6, 0, 0, -6, 3, 3, -9, -5, 3, 3, -9, -6, 10, -2, -2, 0, -3, 4, 5, -3, 0, 8, -1, 10, -1, 0, -4, -2, -9, -9, 9, -4, 4, 6, -5, -7, 4, 2, -3, -5, 2, -3, 9, 9, 0, -1, 4, 3},
{6, 5, -3, -2, 10, -1, 10, 2, -1, -5, 0, -8, 3, -1, -3, -9, -1, -4, 10, 3, 5, -2, 5, 4, -2, -4, 3, -4, 1, -2, 3, -4, -8, 4, -10, 3, 6, 2, -7, -6, -1, 4, 2, 1, -3, -3, 12, -4, 0, 5, 1, 0, -17, 6, -4, 1, 5, -4, 3, 4, -1, -1, 4, -8},
{10, 0, -5, 2, -4, -2, 2, 1, 16, -1, 2, -7, -5, 3, 1, 1, 1, -11, 11, -1, -4, 0, 1, 3, -3, -5, 10, 6, -6, 8, 8, 6, -7, -7, -11, -2, 1, 0, -3, -9, 13, 1, 9, 2, 3, 3, -4, 1, -3, -2, 3, 2, 3, 3, -6, 2, -5, 2, 0, -5, -2, -4, -7, 3},
{-5, -3, 3, -1, 8, -4, -3, 1, 4, -6, 4, -4, 3, 2, 0, -4, 3, -1, 8, -4, -5, -6, -1, 4, 3, -1, 1, -4, -2, -7, 3, -9, 1, 2, 0, 2, 18, 7, -5, -1, 6, 10, -1, -5, 0, -2, 2, 1, -10, -4, 9, 3, -7, 2, -2, 8, 1, -3, 3, 10, 3, -4, 3, 6},
{1, 2, 0, 5, -3, 4, 3, -8, -5, 9, 3, 11, -4, 0, 5, 6, 2, 7, -7, 6, -3, 5, 4, 1, -3, -4, 3, -2, -5, 6, -2, 4, 4, 0, 0, 0, -7, -14, 2, -4, -6, -3, -5, 5, 9, -1, -12, 2, -2, -5, -2, 6, -3, -7, -1, 0, -4, 3, -13, -13, 0, 4, 0, -7},
{-4, -4, 5, 0, 2, 3, -8, -8, 2, 0, 1, 2, -4, 1, 3, -5, 3, 2, -1, -9, -5, -4, -1, -3, 9, 4, -1, 18, 7, 0, 2, 7, -1, -5, -8, 0, 1, 4, 8, -2, 4, 0, 13, -5, -6, 8, 7, 1, -10, -7, 3, -6, 6, 4, 5, -2, 8, 6, 4, -1, 7, -1, -6, -9},
{-5, 3, -7, -1, -1, 1, 3, -6, -9, 0, -1, 1, 2, -1, 1, -4, -2, 12, 2, 10, 3, 3, 6, 2, -9, 4, -5, 6, 3, -7, 1, -10, -2, 8, 7, 5, 6, -9, -9, 0, -2, 2, 3, 1, 0, -5, 1, -5, -3, 3, 2, 2, -1, -2, 4, 0, 5, -4, -7, 4, -2, -6, 7, -9},
{1, -1, -13, -1, -3, -1, 0, 3, -3, -4, -4, -4, 3, 8, -13, 3, -3, -4, 8, 0, 7, 5, -5, -5, -7, 3, -8, 2, 4, -4, 4, -8, -1, -4, 13, 3, 4, 3, -14, 9, 5, 2, 5, -4, -8, -2, 5, -4, 8, 6, -5, -3, 2, 2, 2, 0, -4, -6, 3, 9, -10, -14, -2, 7},
{-1, -1, 12, 9, 1, -6, 2, 7, 3, 3, -2, -7, 2, 2, 1, 4, -2, 0, 6, -1, -4, -5, -7, -5, 2, -13, -3, -27, 1, 0, 6, -1, -2, 5, 0, -2, 2, 4, 6, -2, 7, -1, -19, 2, -1, -6, 0, 0, -2, 2, 5, -3, 2, 3, -13, -6, 0, 2, 2, 1, 1, 6, 5, 1},
{-11, -6, 2, -3, 4, 0, -5, -4, -3, -6, 2, 2, 7, 1, 2, -5, 3, 7, 3, -9, 2, -8, 5, 4, 3, 2, -1, -1, -2, -10, -5, -9, 10, 5, 5, 3, 11, -5, -1, 7, -4, 5, -2, -9, 1, 8, -3, 0, -4, -1, 8, 3, 0, -8, 4, 7, 1, -1, -5, 8, 2, -4, 5, 7},
{4, 0, 4, 0, 4, 2, 8, 4, -4, -5, -1, -5, 1, 0, 2, -5, -1, 9, 7, -1, 0, -9, 7, 3, 2, 1, -2, -3, 3, -5, -2, -2, -8, 18, -3, -2, 3, -1, 3, -2, -2, 3, -6, -2, -3, -11, 2, 2, -3, 2, 6, 0, 2, -1, -1, 1, 1, 1, -1, 1, 5, 2, 17, -2},
{8, 3, -1, -1, -7, 13, 9, -1, -9, -1, 0, 9, -6, 0, 1, -2, 1, 14, -2, 2, 2, 3, 6, 2, 2, 4, -2, -5, 7, 0, -4, 6, 0, 11, 3, 0, -3, -3, 0, 4, -7, 1, -9, 1, -2, -7, 1, -1, -3, -1, -4, 2, -4, -3, 4, 2, -1, 1, -3, -3, 2, 4, 9, -2},
{2, 7, 6, 5, 2, 2, 6, 4, -3, -2, -2, 0, 2, -2, 0, 2, -2, 2, 1, 3, -5, -6, -1, 0, 1, -7, 0, -16, 7, -2, 5, -4, -5, 2, 3, -2, 1, 0, -4, -3, 4, 1, -13, 2, 2, -11, 7, -3, -11, -2, -2, 2, -13, 3, -10, -1, -1, -4, 1, 2, 2, 5, 2, 3},
{0, -1, -2, -4, 3, 2, 1, -7, 0, -2, -2, -3, -4, -6, -3, -2, -1, -3, 1, 0, 4, 0, 6, 2, 1, 14, -4, 24, -1, -2, -2, 3, 1, -3, -1, 1, 0, 0, 5, 3, -7, 1, 15, -3, -5, 7, 0, -1, 1, 1, -3, -1, 3, 0, 15, 2, 2, 0, -1, 0, 1, 1, -4, -1},
{-1, -3, 7, 9, -4, 3, -3, 2, 5, 1, -1, 0, -1, 8, 2, 2, 0, 0, 3, -9, -3, -2, -4, -1, 2, -11, 0, -6, 4, -1, 4, 1, 0, 2, 6, -4, 2, -5, 1, 5, 1, 2, -4, -2, 0, -1, -1, 0, -4, 0, 0, -1, -1, -7, -8, -1, -6, 3, -4, 0, 3, 0, 3, 1},
{-2, 0, -2, 1, -4, 1, 2, -1, -2, -1, 3, 1, -3, 8, 3, -2, 3, -1, -2, 5, -3, 1, -2, -1, 2, -1, 3, -3, 6, -1, 7, -3, 0, -1, 7, 12, 0, -1, -3, 7, 8, 0, -6, -1, 1, 4, 0, -1, -5, -3, 2, 1, -1, 2, 8, 0, 5, 2, -1, -2, 1, -3, 0, -4},
{11, -7, -2, 1, -11, -3, 5, -4, 4, 3, 1, -8, -16, 6, 1, -5, 2, 2, 5, 3, 2, 7, 0, -1, -2, 6, 1, 14, -2, 4, -4, 7, -5, 7, -2, 2, -2, -2, 2, 0, -2, -1, 7, 1, -9, 0, -4, 7, 6, -2, 6, -5, 7, -3, 11, -2, 1, 5, -2, -6, 0, -5, 6, -10}}},
{/* ask */ {
{8, 1, 10, 10, -4, 11, -3, -4, -5, -10, -4, 4, -3, -12, 8, -5, -5, -5, 1, 5, 4, 4, -4, -3, 6, -1, -5, -4, 6, 8, -5, 4},
{-6, -6, 4, 3, 2, 5, -11, -2, 5, -8, 6, -1, 6, 2, -7, 9, -1, -4, -1, -6, 10, 3, 5, -2, -4, -5, -6, 0, 5, 0, -5, 7},
{6, 2, -11, -7, -5, -5, 2, -4, -5, 1, 10, -3, -2, 5, -2, 0, 5, 4, 5, -3, -1, 3, -3, 1, 0, 2, 2, 5, 0, -10, 9, -4},
{-4, -2, 10, 5, 5, 4, -2, 6, 4, -1, -9, 3, 3, -4, 1, 2, -5, -3, -6, 2, 1, -3, 3, -1, -1, -3, -2, -5, 0, 9, -9, 5},
{-1, 3, -8, -3, 0, -5, 3, 1, -3, 4, 4, -2, -3, -2, -3, -5, 3, 4, 1, 1, -2, -1, -2, -2, 1, 3, 5, 2, -7, -3, 8, -1},
{5, 4, -4, -7, -8, 3, -1, -3, -5, -3, 11, 0, -1, -1, -5, -6, 1, -5, 3, 2, 2, 2, -4, 4, 0, 5, 3, 12, -2, -11, 12, -1},
{8, 0, 1, -4, -2, -3, 4, -1, -6, 3, 7, -4, -3, 1, 0, -2, 3, 1, 4, -4, 0, -8, -6, 1, 2, 1, 4, 4, -9, 5, -3, -1},
{-11, 3, -15, 2, 9, -13, 4, 7, 4, 8, -3, -2, -2, -2, -2, -3, 1, 11, -3, 2, -6, 0, 4, -8, -1, 2, 6, -8, -8, 3, 8, 0}},
/* label */ {
{3, -12, -3, -6, -7, -1, 14, 2, -2, -1, -8, -14, -6, -6, -2, 1, 2, 0, 5, 2, 0, 3, 6, -8, 1, -4, 2, 2, -12, -6, 0, -12},
{-2, 5, -1, 13, 5, 5, 3, -4, -2, 1, -6, 8, -2, -5, 1, -4, -4, 2, 2, 5, -9, 10, 2, -8, 4, -3, 4, -1, 3, -3, 4, -7},
{-3, -6, 0, 1, 3, -3, -6, 11, 5, 1, 8, 11, 6, 4, -4, 4, 2, -1, -4, -4, 7, 1, 12, 0, -6, -4, -2, -3, 10, 6, -1, 9},
{3, 7, 0, -2, -3, 3, 4, -8, -4, 0, -9, -8, -6, -4, 4, -5, -3, 2, 4, 4, -8, -1, -11, 1, 5, 4, 0, 3, -9, -6, 2, -8},
{-3, -6, 0, -4, -3, -9, -1, 7, 2, -1, 4, -3, 3, 3, -3, 5, 2, -3, 1, -5, 8, -7, 4, 5, -2, 6, -4, 6, -10, -1, -2, -7},
{-6, -6, -6, 2, 5, -17, -5, 12, 6, 4, 4, 1, 3, 1, 2, 4, 0, 3, -2, -6, -2, -4, 14, 1, -1, -3, -12, -11, -9, 2, -2, 11},
{-5, -4, 11, -3, 1, -11, 4, 5, 4, 4, -12, -8, 1, 1, -3, 3, 4, -5, -5, -3, -2, -4, 1, 1, -2, 8, 5, -3, -5, -9, -7, -3},
{3, -3, 0, -7, -13, 8, -2, 5, -2, -8, 8, 0, 2, 4, -5, 3, 0, -4, 6, -3, 14, -7, -7, 6, -2, 7, 5, 14, -1, 3, 3, -13}},
/* tell */ {
{7, 7, -7, 1, -9, 0, -5, -11, -18, -2, 4, 7, -4, -3, 11, -12, -7, -4, 4, 8, -6, 8, -4, 5, 7, 2, 2, 5, -7, 14, 7, 2},
{-14, 2, 0, -2, 7, -4, 0, 1, 1, 8, -5, 1, 7, 3, -9, 8, 5, -17, -5, 0, -9, -8, -4, 4, -5, 6, 10, 9, -1, -5, -2, -4},
{20, -3, -7, -6, -16, 5, 18, -2, -13, -3, -1, -5, -8, -5, 3, -5, 0, 7, 10, 6, -1, 2, 3, 2, 1, -7, -2, 7, -12, 1, 3, -9},
{-7, -3, 0, -1, 7, -4, -1, -6, 4, 4, -3, 3, 9, 2, -9, 12, 9, -16, -1, -6, -7, -1, 2, 3, -3, 3, 3, 9, -4, -18, -1, -11},
{1, 6, 3, 8, -6, -3, -1, -15, -1, 2, 0, 0, -12, -5, 17, -7, -7, -1, 8, 0, -9, 1, -1, 5, 14, 7, -4, -5, -8, 19, 1, 0},
{7, 5, -3, 1, -3, 2, 3, 0, -13, -1, 0, 5, -8, -4, 4, -17, -5, 15, 2, 10, -5, 6, -4, -7, 4, -4, 3, -4, 7, 4, 5, 3},
{9, -2, -6, 4, -14, -2, -4, -4, -7, -3, 0, 14, -10, -12, 5, -8, 3, 7, 10, 2, -11, 13, 5, -6, 12, -2, 1, 3, 10, 0, 7, -2},
{-4, -7, 0, 1, -3, -4, -7, -2, 13, 0, 1, -2, 6, 1, -4, 19, 8, -15, 2, -12, 5, -3, 7, 6, -1, 3, -3, 6, -5, -7, -2, -5}},
/* join */ {
{7, 2, -2, -6, 11, -6, -9, 0},
{12, 7, 6, -1, -7, -1, -15, -5},
{6, -9, -1, -12, -6, -10, -6, 9},
{1, -4, -5, -9, 1, -5, -9, 2},
{-3, -5, 8, -8, -4, -3, -9, -1},
{-3, -4, 6, -2, -4, 1, -2, -2},
{3, 0, 14, -2, -8, -9, -9, 6},
{-10, 9, -10, 10, -1, 6, 7, -3},
{-1, -18, 1, -11, 9, 2, 8, 4},
{4, -3, 11, 0, 2, -4, -6, 1},
{-5, 4, -14, -1, 10, 9, 2, -11},
{-4, 3, -2, -7, 1, -3, -1, 3},
{-6, -7, 5, -14, -7, 2, -5, -6},
{3, -15, 6, -19, -6, -9, -9, 6},
{20, 2, 10, -1, 11, -21, -11, 20},
{-22, 3, -9, 14, -6, -25, -4, 28},
{1, 3, 8, 7, -4, 3, 1, -2},
{-8, -4, -10, -3, 0, 1, -4, -4},
{3, 1, 0, 13, 17, 4, 15, 3},
{0, -2, 4, -14, -15, 0, -16, -8},
{0, 8, -12, 4, 7, 10, 2, -12},
{-3, -5, -1, -9, -4, 0, 0, 2},
{-1, -11, 17, 8, 17, 6, 25, 4},
{3, 2, 6, 2, 6, -9, -8, 4},
{7, 6, -3, 8, 13, -4, 3, 8},
{-7, 6, -17, 7, -1, 1, 0, 0},
{0, 13, -2, 10, -9, 6, 3, -5},
{-14, 6, -4, 9, 5, 12, 5, -13},
{14, -2, 2, -3, -7, -9, -1, 9},
{-10, 4, -2, 6, 7, 7, 1, -8},
{-9, 10, -6, 11, 8, 13, 7, -12},
{7, 0, -1, 0, -7, 3, 1, 0}},
/* near */ {
{-8, 21, 27, 5, 2, 0, -6, -11, -2, -2, -4, -10, -3, -19, -12, -2, -12, -4, -4, -3, -4, -5, -2, -14, -7, -1, -10, -15, -11, -10, -10, -13},
{-5, -19, -21, -13, -3, 2, 1, -3, -3, -8, -9, -12, -6, 6, 13, 13, 4, 3, 7, 13, 9, 0, 8, 3, 5, 0, -8, 13, 0, 3, 5, 4}},
/* up */ {
{15, -4, 0, -7, 3, 8, 4, -12, 2, 5, 0, 3, 10, 6, -7, -8, 9, -10, 0, 0, -1, -1, 6, 3, -6, -22, -5, 8, -1, -16, -1, -7},
{16, 0, 1, 1, -10, -22, -9, -1, -2, -2, 4, 6, -2, 0, 12, -1, -6, 0, 2, -8, 4, -9, -1, 1, 10, -1, -9, -14, 1, -4, -2, 4},
{12, 0, 8, 21, -4, 3, 2, -3, -2, -5, -1, -1, -5, -11, 9, 2, 7, 5, -1, -2, 1, 9, -5, 2, 10, 8, -8, -3, 2, -2, -3, -4},
{0, 1, 1, 5, -8, -3, 3, 4, -4, 1, -2, -3, -9, -9, 7, 2, 1, 1, 3, 0, 4, -5, -4, 3, 12, 4, 3, 0, 5, 13, 0, -3},
{3, 7, -3, 0, 12, 0, 4, 6, -4, 0, 0, 5, 3, 2, 2, 1, -12, 4, -7, 7, 3, -4, -5, 1, -5, 0, 3, -4, -5, 5, 2, 7},
{8, 2, 19, -7, 0, 5, 5, 0, 1, 5, -13, -3, -1, 4, 9, 0, 4, 4, 2, -3, -9, -7, 1, 10, -2, 0, -4, -7, 1, -11, -19, 3},
{3, -1, 8, 4, -1, 11, 0, 1, -4, -7, 0, -7, -10, -5, 5, 2, 7, 7, 3, -2, -1, 0, -5, -2, 8, 8, -1, -1, -1, 12, -7, 1},
{11, 6, 1, 6, 0, -2, -7, -9, 1, -7, 7, -4, 2, 5, 3, -3, -1, 0, 0, -2, 13, -1, -1, 3, 1, -1, -9, -11, 3, -12, 1, 6},
{1, 6, -5, 0, 14, -1, 5, 5, -6, 0, 0, 3, 0, 0, 6, 2, -12, 5, -5, 6, 1, -4, -6, -1, -1, -2, 3, -8, -9, 7, 2, 9},
{9, -16, -1, -3, -5, -9, 2, 10, 1, -1, -3, 16, -2, -10, 2, 1, -3, -3, 4, -6, -2, -5, 7, -5, 7, -6, -6, -4, -1, 2, 1, -6},
{9, -14, 0, -3, -6, -11, 3, 9, -2, -2, -3, 20, -2, -11, 4, 4, -3, -2, 3, -7, -3, -4, 4, -5, 7, -5, -4, -6, 1, 3, 0, -3},
{-1, 0, -2, 0, -5, -1, -12, 1, -2, -24, 3, 0, 0, -3, -2, 1, -2, 1, 1, -2, 11, 6, 2, -5, 2, -3, -3, -6, 13, -8, 4, 5},
{-7, 5, -3, 2, 9, 1, -2, 5, -5, -4, 3, -2, 0, -1, -2, 3, -6, 5, -4, 8, 5, 3, -5, -7, -3, 1, 9, -4, -1, 6, 2, 13},
{15, 4, 2, -1, 6, 3, -15, -9, 3, -1, 8, -4, 4, 13, 6, -3, -13, 9, 3, -3, 8, -3, 0, 6, -3, 0, -24, -6, -4, -3, 1, 4},
{0, -1, 0, -6, -10, 3, 0, 6, 0, -4, 1, 3, 1, -3, -11, 1, 11, -7, -5, 4, 8, 1, -4, -1, -5, 5, 10, 15, 7, -9, 3, -5},
{-7, 3, 3, 2, -4, -8, 0, -3, -2, -3, 0, 2, -1, 2, 0, 0, -3, -11, -3, 7, 1, 14, -1, -7, 2, -1, 7, -9, 13, -2, -2, 5},
{-8, 8, -2, 1, 7, -2, 5, 10, -5, 2, -4, -2, -1, -4, 0, 0, -14, 5, -6, 8, 6, -13, -7, -3, -1, 2, 9, -4, -2, 8, 3, 6},
{-4, -1, 2, 0, 4, 12, -4, -19, 5, 3, -1, -15, 1, 6, 0, 1, 8, -2, 8, -5, -6, 1, 8, 1, -1, -3, -10, 1, 3, -15, -6, 2},
{-3, 3, -2, 0, -7, -2, 3, -2, -5, 2, -1, -6, -8, -4, 7, 0, -1, -6, 5, 1, 2, -8, -3, 5, 10, 2, 4, 3, 3, 14, 1, -5},
{-4, 3, 3, -4, -2, -2, 6, 4, 0, 4, -7, -5, -1, -1, -2, -3, -5, -2, -2, 2, 5, -20, -2, 2, -2, 1, 6, 2, 1, 3, 0, -3},
{2, 2, -20, -1, 0, 3, -3, 0, -6, -4, 11, -3, -2, -7, -3, -2, 1, 2, 4, -2, 10, -1, -3, -4, 2, -2, 3, 8, -12, 7, 15, 2},
{-3, 5, 1, 2, -5, -11, 0, -9, -3, 2, -1, -2, -3, 4, 4, -2, 2, -20, -1, 6, -3, 12, -2, -2, 4, -3, 9, -7, 10, 6, -7, 10},
{0, 2, 15, 2, 12, 22, 3, 3, 3, -2, -6, -1, -2, -6, -1, -5, 9, 0, -4, -1, -2, -4, -2, -7, -3, -3, -2, -7, 9, -8, -8, 1},
{5, -2, 4, 1, 7, 15, -5, 13, 10, -1, 3, 1, 5, 2, -4, 1, -6, 16, 1, -4, 7, 0, 5, 3, -8, 3, -26, 4, -2, 0, 5, -6},
{-4, -4, -12, -4, -5, -9, -4, -1, -3, 1, 6, 6, 0, 3, 3, 3, -2, -4, 0, 1, -3, 6, 1, 5, 1, 2, 2, 6, -16, 16, 4, 5},
{-9, -2, 2, 2, -7, -11, 1, 0, 6, 6, -5, 2, 2, -5, -8, -7, 9, -13, -6, 8, -1, 9, 3, -10, -3, -1, 8, 1, 5, -2, -1, 4},
{13, 1, -1, -4, 4, 17, 2, -7, 0, 4, 0, -3, 2, 1, 1, -9, 1, 4, 3, 1, -2, -1, 8, 2, -4, -19, -17, -1, 1, -1, 1, -2},
{13, 4, -2, 2, 12, 13, 1, -5, -2, 1, 2, -2, 1, 1, 2, -5, 1, 7, 0, 0, 2, 0, 0, -6, -2, -21, -4, -15, 9, -5, -1, 7},
{3, 2, 15, 2, 2, -2, 3, -4, 1, 3, -11, 7, 3, 7, 4, -1, 1, -5, -3, 2, -6, -2, 0, 8, 0, 1, -2, -3, 2, -13, -13, -5},
{-10, -6, -1, 6, -8, -9, -8, 7, 1, -2, 3, 12, -1, -7, -5, 1, 4, -1, 0, -1, 3, 17, 0, -6, 3, 7, 5, 7, 2, 6, 2, -3},
{-4, 0, 11, 12, 5, -6, 3, -9, 1, 2, -4, 1, -2, 3, 5, 0, 5, -12, -2, 2, -6, 12, 0, 0, 5, 1, 0, -10, 0, 0, -16, 1},
{-15, 1, 5, 5, 6, 10, 0, -1, -4, -7, 0, -14, -6, -2, -3, 2, -2, 2, -1, 4, 7, 2, -3, -11, 0, 1, 4, -7, 7, -1, -1, 9},
{6, -4, 4, -10, -12, 1, 5, 12, -2, -2, -4, 1, 0, -2, -8, 2, 1, 2, -13, 8, -4, 4, -3, -5, -11, 3, 8, 7, 2, 0, -4, 3},
{5, 5, 3, 12, -1, -1, -12, -5, -2, -9, 5, -6, -1, 0, 0, 5, 4, 3, -2, 0, 10, 7, -8, 2, 2, 10, 1, 0, 7, -6, 0, 7},
{10, 0, 3, -4, -7, -5, -2, 11, 0, 2, -7, 5, -4, -16, 2, -4, 11, 7, -4, 1, -8, 5, -4, -5, -1, 5, 6, -2, 5, -7, -3, 11},
{10, -1, -2, -10, 0, -8, 1, 8, -6, -8, 1, 18, 5, 3, 5, 3, -22, -4, -3, 2, -4, 8, -1, -3, -1, -11, -1, -9, 2, -1, 1, 0},
{8, -18, 0, -2, -4, -6, 3, 10, 2, 0, -3, 13, -2, -9, -1, 1, -2, -1, 5, -6, -3, -4, 9, -5, 5, -7, -6, -2, -1, 1, 1, -8},
{-11, -13, 8, 2, 7, 8, 0, 9, 3, 0, -4, 1, 1, -3, -15, 0, 1, 8, -1, 3, -3, 8, 4, -10, -9, -2, 2, 13, -4, 6, -1, -9},
{0, 4, -11, -1, -2, 0, -2, 1, -5, -4, 4, -5, -2, -7, -3, -1, 0, -1, 2, -1, 12, -8, -3, -3, 2, -3, 5, 1, 2, -2, 9, 5},
{-6, 1, -9, -5, -5, -7, -7, 5, -4, -11, 4, 7, -2, -6, 0, -1, -3, -4, 3, -4, 10, 2, 3, -4, 5, -7, 5, -4, 9, 1, 7, 2},
{5, 0, 4, 20, -4, -8, 1, -3, 4, 0, -3, 2, -5, -10, 9, -6, 3, 1, 2, 0, -1, 15, 3, -5, 9, 1, -4, -9, 4, 1, -3, 0},
{13, 0, 8, -5, 2, 5, 4, -4, -2, 3, -5, 4, 12, 9, 1, -1, 2, 2, -6, 2, -8, 3, -1, 8, -8, -4, -6, 2, -5, -14, -10, 0},
{1, 1, 3, -2, 0, -3, 1, 1, -3, -3, -2, 4, 0, 2, 3, 3, -9, -4, -1, 0, -1, 0, 1, -9, 3, -10, 2, -20, 21, -9, -4, 3},
{8, 2, 6, 11, 14, 11, 8, -4, -3, 2, -5, 6, -2, 1, 7, -2, -5, -4, 0, 3, -1, -5, -2, -4, 4, -15, -2, -13, 8, -1, -5, -9},
{7, 0, 3, 10, 1, -13, 4, -4, 0, 2, -2, 8, -2, 1, 8, 0, -8, -19, 1, 0, 2, -4, -1, 0, 15, -5, 1, -9, 4, 4, -2, -8},
{3, 7, -4, 0, 14, 0, 5, 6, -4, 0, 0, 5, 2, 1, 4, 2, -11, 5, -7, 7, 2, -4, -5, 1, -4, 0, 3, -5, -6, 5, 2, 8},
{13, 0, 4, 9, 6, 10, 9, -9, -4, 4, -3, 0, -1, 1, 4, -7, -1, 3, 1, 2, 0, -8, -1, -4, 2, -21, -8, -8, 4, -2, -4, -7},
{8, 3, 1, -4, -6, -8, -1, -13, -1, 1, -2, -2, -4, 5, 9, -6, 7, -18, -1, 6, -11, 21, 0, -1, 2, -3, 4, -10, 1, 1, -14, 16},
{2, 3, 11, -1, -5, -3, 3, 7, 0, -1, -2, 1, -1, 5, -1, -2, -22, 0, -12, 13, 5, -5, -7, -2, -3, 4, 6, -6, 7, 4, -2, 3},
{3, 3, 10, 8, 3, 12, -3, -13, -2, -9, 2, -9, -3, 3, 4, 3, 4, -3, 2, 1, -2, 8, -4, 2, 3, 7, -6, -2, 3, -11, -5, 1},
{7, 4, 9, -8, -2, 8, -1, -1, 5, 2, 3, -6, 2, 14, 4, -3, -16, -1, -3, 0, 4, -12, -2, 8, -6, -2, -5, -12, 10, 6, -6, 5},
{3, 2, 16, 0, 2, 0, 3, -3, 1, 4, -12, 4, 2, 6, 6, 0, 2, -4, -2, 0, -7, -3, 1, 9, 0, 0, -3, -6, 5, -13, -16, -1},
{2, -1, 0, 0, -16, -12, 2, 3, -5, 2, -4, -6, -9, -9, 5, 1, 1, 0, 3, -1, 3, -9, -2, 0, 11, -1, 5, -4, 8, 11, -3, 4},
{7, 2, 3, -5, -3, -6, -3, 10, -3, -2, -4, 29, -2, -7, 4, 3, -4, -8, -3, 2, -9, 15, -5, -1, 3, 8, 6, 2, 4, -4, 0, -1},
{6, 3, -1, 0, 0, 2, 1, -1, -4, 4, 2, 4, -1, 3, 4, -3, 1, 3, 0, 3, -5, -2, -6, 9, 0, 7, 0, 9, -14, 11, 0, -1},
{-8, -5, 0, 15, 1, 3, -1, -3, 1, -3, 0, -8, -3, 0, -2, 6, 9, 4, 1, -1, 0, 7, 0, -5, 2, 3, -2, 1, -2, 5, -2, -1},
{3, 4, -3, 0, 2, 5, 0, -2, -5, 0, 4, 0, -1, 4, 3, 1, -6, 2, 1, 2, 1, -3, -6, 3, 1, 2, 1, 5, -10, 15, 2, 0},
{-10, 0, -6, -8, 0, -1, -3, -6, 6, 4, -2, -10, -1, -3, 2, -5, 3, -4, 5, -2, -7, -2, 11, 0, 0, -3, -3, -2, -7, -3, 2, 8},
{1, 3, 2, 0, 2, 1, 1, 1, -1, 2, 0, 0, -1, 8, 6, 7, 0, -10, -1, -2, 0, -16, -5, 14, 3, 6, 2, 1, 5, 18, -6, -2},
{-10, -1, -11, -8, -3, -1, -3, -2, 7, 3, 1, -3, 3, -1, -3, -6, 3, -13, 2, 0, 1, -2, 11, 2, -2, -8, 1, 5, -2, 5, 8, 2},
{11, 1, 1, -7, 4, 1, 6, 4, -3, 0, -1, 5, 7, 10, -1, -4, -12, 3, -11, 10, 0, 3, -3, -1, -13, -9, 1, -5, -4, -3, -1, 5},
{-3, 2, 17, 0, 1, -3, 4, -7, -1, 1, -8, 0, -1, 8, 7, -1, -4, -11, -1, 3, -5, 1, 1, 0, 3, -2, -2, -15, 6, -10, -17, 2},
{11, 0, 8, -7, -11, -3, 5, 11, 0, 7, -16, -6, -4, -8, 10, -3, 6, 11, -4, 0, -12, -9, 0, 3, -4, -2, 1, -10, 1, 9, -14, 12},
{-6, -1, -2, -4, -2, 5, 7, -7, -1, 8, -5, -11, -3, -4, -1, -5, 5, -3, 4, 5, -3, -6, 6, 2, 0, -7, 2, 6, -2, 3, 1, -3}},
/* lift */ {7, 9, 12, 12, 15, 8, 10, 16, 11, 18, 14, 13, 18, 15, 12, 14, 12, 23, 8, 12, 9, 5, 12, 8, 0, 12, 6, 4, 13, 13, 18, 8, 11, 15, 12, 14, 20, 14, 8, 8, 5, 9, 15, 12, 17, 14, 4, 4, 17, 12, 13, 12, 11, 10, 13, 20, 4, 11, 9, 8, 17, 12, 1, 10},
/* down */ {
{0, 5, 0, 0, -1, -9, -4, 5, -3, 0, 2, -1, -4, 9, 3, -3, -3, -5, -1, -1, -1, -2, -3, -1, 0, 1, 12, 11, 0, 1, -2, -11, 4, 1, 7, 4, 0, -4, -1, -3, 3, 4, 0, 3, 3, -2, 12, -3, -2, -7, 7, -5, 1, 11, 1, -2, -2, -2, 5, -6, 0, -11, 0, -1},
{-3, 0, -2, -1, 11, -1, -3, 3, 11, -3, -3, 2, 6, -1, -5, 1, 11, 0, 1, 7, 1, 9, -4, -1, -5, -2, -6, 0, 4, -7, 5, 4, -11, 3, -5, -3, -4, -12, 4, 0, -1, -6, 3, 5, 1, 11, -6, 10, 2, 7, 4, 4, -1, -2, -1, -3, 1, 1, 6, 1, 2, 10, -8, 0},
{2, 2, -1, 1, -2, 1, 2, 5, -4, 1, 1, 0, -1, 9, 2, 3, -2, -2, 0, 0, -15, 2, 0, 12, -13, -1, 2, -5, 3, 2, -1, 3, 4, 2, 1, -3, 1, 11, -9, -8, 1, 1, 2, 4, 1, -3, 5, 0, 4, 1, 3, 2, 1, 0, 0, -1, -3, -9, 0, -15, -2, 2, 1, 0},
{-5, -1, 6, 2, -2, -11, 2, 3, 1, -1, -2, 1, 2, 3, 1, 2, 0, -2, 0, -2, 0, 3, -5, 7, -5, 10, -1, -1, 3, 1, 9, 4, -4, 7, -5, -16, -1, 3, -1, -6, 8, -9, -3, 6, 3, -1, 5, 2, -6, 5, -14, -1, 0, -12, 0, 7, 1, -5, -3, -7, -8, 8, -6, 0},
{5, -12, 0, -4, 3, -2, 2, 0, 5, -7, -10, 0, 3, 2, -3, -3, 2, 5, -3, -3, 1, -1, 2, 1, -1, -6, 4, 6, 7, -9, 7, 3, -3, 0, -4, 1, -6, -8, -1, -4, 2, -1, 2, 10, 1, 4, 5, 1, -3, 5, -2, 5, -10, 5, 0, 3, 0, 3, -1, 0, 1, 7, -11, 1},
{7, -17, -1, 0, 0, 7, 7, -2, 1, -9, -15, -1, 1, -2, 1, -5, 0, 6, 1, -2, 1, -12, 15, -5, 5, -10, 6, 4, 4, -1, -3, 4, -2, -2, 1, -2, -6, -4, 0, 2, -4, -1, 1, 11, -4, 1, 7, -14, -1, 8, 1, 5, -4, 2, 0, 0, 1, 2, 2, 4, -1, -2, -1, 1},
{-6, -4, 0, 1, 1, 4, -1, -3, -1, 1, 0, -2, -2, -10, 2, -7, -1, -1, 2, 3, -1, -14, 12, -14, 4, -5, 3, 3, 6, -1, -2, -3, 2, -3, -2, 1, 1, -9, -1, -1, -1, -4, 3, 17, 3, 1, 19, -20, 2, 1, 1, 6, -1, -7, 3, 0, 0, 0, 7, 0, 1, 5, 3, 4},
{-7, -2, -3, 1, 1, 0, 1, -7, 0, 2, 2, -1, 0, -8, 3, -3, 1, -5, 2, 1, 0, -9, 15, -6, 7, -3, -3, 1, -10, 5, -8, -2, 4, -4, 9, 8, 1, 4, 0, 4, -5, -6, 3, 1, -3, 1, 1, -10, 2, -8, 4, -8, 1, 12, 1, -4, 0, 0, 3, 1, 0, -13, 7, 0},
{4, -1, 0, 0, -3, 2, 2, -2, -5, 1, 2, 1, -3, 7, -9, 8, -4, 1, -1, -7, -4, 9, 0, 15, -3, 5, 1, -3, 1, 2, 6, 1, -4, -4, 0, 5, 1, 4, -5, 1, 3, 3, 1, -10, 1, -4, -15, 9, 3, -4, 8, 2, 0, 4, -4, 1, -7, 2, -4, 2, 1, 3, -3, -3},
{4, 0, -2, 1, 1, 11, -2, -3, 0, 0, 0, -10, -1, 2, -4, -2, 1, 0, 3, 4, -1, 5, -11, 2, -2, 5, 4, -9, 7, -4, 1, -9, -1, -5, 1, -5, 1, 7, -2, -5, -3, 5, -13, -7, 0, 1, -5, 9, 1, -1, 4, 9, 1, -3, 5, -2, 4, 2, 7, 2, 0, 2, 10, 7},
{3, 6, 2, 0, 1, -9, 0, 15, 1, -2, -2, 8, 2, 24, 0, 2, 0, -3, -2, -2, 4, 4, -3, 18, 2, -2, 6, 5, -6, 0, -1, 2, -3, 14, -3, -6, -3, -1, 5, 0, 3, 2, 0, -5, 1, 1, -2, 3, 0, 4, 5, -7, 0, -1, -2, 1, 1, -3, 0, -2, 0, -3, -5, -5},
{6, -1, 3, -1, 0, 2, -1, -1, -2, 5, 8, 2, -3, -3, -1, -1, -3, -18, -4, -5, 1, -5, 1, -2, 8, 1, 3, 0, 6, 9, 6, -10, 0, -2, 1, 8, 4, -3, -4, 6, 6, 7, 1, 6, 2, -1, 5, 3, 0, -14, -3, 4, -6, 10, 3, -3, 0, -11, -1, -2, 2, 2, -3, -10},
{8, -8, -23, -13, 3, 4, -20, 1, 2, -7, -6, 2, 1, 2, 1, 1, 0, -1, -11, -2, 1, 5, -8, 4, 2, 0, 7, 7, 6, 2, 6, -9, 4, -4, -2, 8, -7, 1, -2, 1, -15, 10, 0, -4, -7, 3, 6, 12, 2, -14, 1, 6, -12, 6, 0, -2, 0, 0, -2, 2, 6, 6, 1, -3},
{2, 0, -8, -6, 7, 11, -4, 1, 5, -4, -4, 2, 4, 4, -5, 2, 3, 3, -4, 1, -3, 5, -4, 9, -3, -13, -3, -4, 6, -7, 3, 2, 2, -1, -12, 4, -5, 1, -2, -2, -7, 10, 6, 3, 1, 6, -2, 4, 12, 2, 11, 9, -5, -13, -2, -2, 1, 1, 1, 1, 13, 15, 2, -2},
{-18, 16, 8, 6, -2, 0, 2, 7, -1, 5, 7, 0, -4, 8, -11, 3, -2, -5, 6, -1, -1, 8, -12, -1, -4, -1, -2, 2, 3, -7, 7, -1, -12, 1, -3, 1, 3, -18, 1, 3, 12, -8, 6, 4, 12, -2, -1, 9, -5, 1, 2, 3, 7, 1, 2, -3, 0, 1, 5, -3, -7, 8, -2, 1},
{-6, 0, 2, 2, 0, 7, 4, -9, -1, 4, 4, -1, -3, -7, -4, -6, -1, -2, 1, -1, -3, -5, 1, -4, 9, -8, -7, -12, 4, 4, 3, -6, -1, -4, -2, 11, 3, 0, -5, 5, 0, 5, 0, 1, 1, 0, -5, -4, 0, 0, 6, 6, 1, 3, 2, 3, 2, -3, 8, -3, -2, 4, 3, -4},
{14, -7, 5, 2, -2, 7, 2, 0, -2, -4, -6, 1, 0, -5, 8, -4, -2, 3, 0, -2, 2, -8, 7, -17, 5, 7, 5, 4, 7, 6, 0, -2, -2, 1, 7, -8, -3, -9, 2, 3, 6, 7, -4, 0, -7, -2, 3, -2, -8, 2, -7, 7, 0, 2, 2, 3, -2, -2, 1, 2, -4, -6, 9, -1},
{-7, 1, -1, -1, 0, 1, 1, 1, 2, -4, -5, -1, 2, 7, 1, -7, -2, 2, -2, -3, 0, -11, 13, -4, 7, -4, 8, 11, -5, 2, -6, 1, 4, 3, 8, -4, -3, 5, -1, -5, 0, -1, 0, 4, -5, 1, 16, -13, -3, 0, 4, -3, 1, -3, 1, 2, 2, 1, -3, -5, 1, -7, 18, 0},
{4, 5, 20, 9, -4, 2, 15, 1, -4, 23, 15, -2, -2, 3, -2, -2, -2, 14, 8, 0, -1, -3, 1, 1, -3, -1, 1, -4, -2, 0, -2, 7, -6, 0, -3, -7, 23, 2, 1, 1, 14, -8, -4, -6, 3, -4, -10, -4, -4, 15, 0, -2, 8, -7, -1, 7, -1, 9, 0, 7, -6, -3, -1, 5},
{-7, -3, -12, -7, 6, 0, -10, 1, 6, -17, -13, -1, 3, 3, -2, 3, 4, -8, -5, 1, 0, 6, -4, 4, -2, -1, 0, 4, 4, -8, 3, -3, 5, 0, 1, 8, -17, 0, -2, -6, -7, 6, 4, 8, 0, 6, 10, 9, 6, -5, 3, 3, -8, 4, 3, -7, 3, -5, -1, -8, 8, 7, 2, 0},
{-5, 2, 1, 1, 0, -10, -1, 11, 0, -4, -3, 13, 3, 9, 3, 3, 2, 0, 2, 1, 9, 3, -2, 14, -2, -1, 1, 5, -8, -3, -4, 7, -2, 11, -4, -9, -4, -4, 11, 3, 1, -6, 3, -2, 2, 0, -1, -2, 1, 1, 2, -9, 1, -6, -3, 2, 1, 1, 0, 4, -1, -5, -6, -1},
{8, -5, 5, -1, 0, 3, 4, -1, 0, -1, 0, 2, 0, 1, -3, 4, -2, -2, -5, -8, 0, 5, -4, 12, 2, 6, 0, 0, 4, 8, 9, 1, -4, 1, 1, 4, -2, 1, -4, 1, 10, 9, -4, -5, -5, 0, -7, 13, -5, 3, -11, 4, -3, 8, 1, 4, 1, -6, -10, -5, 1, 4, -3, -6},
{6, 1, 1, 2, -12, 5, 0, -4, -14, 7, 8, -2, -13, 1, -2, -2, -18, 3, 2, -6, 1, -3, -2, 3, 7, 3, 7, 4, -1, 4, -3, -12, -3, -11, 5, 9, 7, 0, -1, 6, 1, 3, -3, -14, 0, -13, -5, -2, -15, -11, 2, 2, 3, 7, -1, 0, -4, 7, -1, 7, -3, -9, 6, 3},
{6, -1, 0, 2, 1, 5, 0, -1, -1, 0, 1, -8, -2, 4, -2, -6, -1, -2, 2, 1, 0, -2, -4, -2, 4, -5, 7, -3, 5, -2, -1, -10, -3, 0, -1, -2, 0, -4, -1, -3, -1, 8, -10, -2, 1, 1, 0, 1, -1, 2, 11, 5, 0, 4, 5, -1, 4, -2, 12, 1, 0, -2, 1, 0},
{-8, 17, 12, 7, -4, -13, 4, 3, -3, 16, 21, -2, -2, 2, -3, 5, -1, -3, 6, 1, -2, 9, -11, 3, -10, 8, -7, -6, -5, 0, 6, 3, -6, 3, -6, -7, 13, 1, 0, -3, 17, -15, 0, -2, 15, -5, -7, 6, -3, 1, -6, -9, 8, -6, -1, 3, 0, -2, 1, -3, -9, 1, -13, 1},
{-3, 2, 6, 3, 0, 6, 10, 1, 0, -3, -5, -1, 1, 1, 1, -1, 1, -1, 1, 1, 0, 4, 0, -4, 1, 9, -8, -8, 3, 5, 3, 1, -4, 9, 6, -9, -3, 3, 1, -2, 1, -1, -8, -9, -9, -1, -11, 21, -3, 13, -4, 4, 3, -1, 5, 3, 3, -2, 1, -2, -4, 5, 10, -2},
{-3, 0, -2, 0, 4, 1, -3, -3, 3, 0, -1, 0, 5, -5, 0, 13, 10, -2, 1, 7, 1, 17, -5, 1, -3, 9, -8, -11, -4, -2, 1, 2, 3, 0, 4, -2, -1, 3, 2, 2, -2, -3, -2, -10, -1, 4, -14, 15, 10, -3, -4, -2, 1, 2, -1, -2, 0, -1, 2, 2, 1, 0, 1, 1},
{13, -4, 1, 2, 0, -5, 2, -5, 0, 1, 0, -11, 0, -2, 4, -2, 0, -3, 3, 1, 2, 0, -2, 2, 2, 4, 8, -9, -3, 2, -3, -6, 1, 0, 2, -6, 2, 12, -1, -5, -2, 1, -15, -8, 0, -1, -4, 1, 0, 0, -4, -6, 1, 5, 6, 1, 7, -3, 4, 2, -2, -9, -4, 3},
{-1, 1, 0, 1, -2, 4, -1, 5, -4, -1, 1, 12, -1, -2, 2, 4, -1, 0, 0, 1, -5, 1, 1, 4, -6, -3, -4, 3, 4, 0, -1, 5, 0, 2, 0, 1, -1, -4, 1, 8, 2, 0, 12, 4, 0, -2, 0, 0, 1, 0, 1, 5, 2, 0, -4, -2, -6, -5, -1, -5, -2, 2, 1, -2},
{-6, -2, 0, 1, 2, -3, 2, -7, 2, 1, 1, -6, 0, -3, -4, -2, 1, -3, 3, 0, 2, 0, 3, 4, 7, 1, 2, -4, -7, 0, -1, -2, -3, -2, -1, 0, 1, 4, 0, -3, -1, -4, -5, -3, 1, 1, -3, -1, 0, 0, 5, -6, 1, -1, 3, 0, 6, 3, 5, 6, 1, -4, -1, 2},
{0, 0, 1, 0, 1, -6, -1, -1, 3, 0, -1, 0, 2, -2, 1, -1, 2, -1, 1, 0, 18, -2, 1, -8, 12, 1, 1, 3, -6, 0, -2, -2, -2, 1, -1, 1, -1, -5, 9, 8, -2, -4, -5, -4, -1, 2, -3, -1, -2, -1, -4, -7, -1, 2, 1, 0, 5, 5, -1, 12, 0, -5, -4, 0},
{-14, 4, -5, -3, 0, 13, -1, 2, 1, -5, -5, 7, 1, 1, 0, -2, -1, 5, -3, -2, 1, -4, 5, -10, 8, -2, -8, 4, -4, 3, -4, 1, -1, 1, 7, 2, -6, -9, 2, 6, -3, 4, 5, -7, -12, 1, -3, 5, 0, 1, 6, 5, 1, 2, -2, -4, -2, 7, -4, 3, 2, 4, 16, -4}}}},
/* say */ {
{-1, 7, -7, -4, 12, -5, -11, -10, 15, 2, 4, 14, 14, 6, 10, -6, -10, -8, -9, 9, -4, 12, -1, 9, -5, 3, -1, -9, -6, -7, -1, 10},
{6, -15, 17, -5, -2, 23, 2, 4, 8, 4, 1, 22, 9, 5, -4, -7, 0, -14, -11, 9, -7, -3, 16, 8, -7, -2, -20, 8, -7, 24, -17, -5},
{13, -1, 4, -3, 8, 12, -1, -11, -8, 1, 4, 5, 7, 5, -1, -4, 4, 11, -3, 8, -5, 25, -3, 7, -6, -9, -9, 1, -7, -13, -2, 6},
{-5, 5, -1, -3, 9, -4, -8, 1, 0, 2, -2, 23, 13, 4, -6, -1, 1, -12, -12, 8, -4, 18, -4, 4, -7, 4, 6, 7, -3, -8, 1, 6},
{6, 2, 0, -4, -12, -6, -3, -1, 2, 1, -2, 14, 10, 2, -4, -9, -7, 7, -9, 9, -4, 17, 1, 5, -6, -4, 0, 4, -7, -6, 3, 9},
{9, 2, 1, -3, 11, 14, 9, 7, -3, -2, 0, 23, 11, 5, -7, 0, -2, 6, -13, 8, -4, -3, -4, 0, -8, -7, -1, -4, -3, -4, 1, 0},
{14, -1, 1, -5, -7, 11, 5, 9, -5, 1, -11, 25, 8, -2, 3, -6, 2, 4, -4, 8, -6, -6, 0, 1, -5, 2, 2, 0, 6, -4, -4, 11},
{7, 2, 1, -3, -7, -13, -3, 6, -2, 3, 1, -2, 9, 4, -5, 1, -6, 9, -10, 6, 1, -4, -5, 0, -7, 2, 4, -3, 0, 2, -2, 11},
{-1, 3, -1, -3, 8, 4, 9, 10, -4, -2, -4, -4, 3, 3, -4, -1, -8, 0, -10, 7, 3, -7, -4, -5, -5, -13, 6, -4, 4, 6, -1, -2},
{-1, 6, -4, -3, 9, 10, 5, 7, -4, -6, -1, 2, 0, 5, 5, 2, -16, 1, -5, 5, 5, -12, -3, -4, -1, -10, 2, -6, 6, 7, 4, 1},
{-15, 2, -1, -5, 1, 19, 4, 7, -2, -1, -2, -6, -2, 2, -5, 1, 9, 5, 0, 0, 0, -5, -2, 1, -7, 7, 2, -1, 3, 4, 0, 14},
{7, 4, 15, 4, 7, 15, -1, -7, 1, 5, 4, -8, -5, 9, 8, -8, -15, 7, 5, 5, 2, -7, -2, 5, 3, 3, -19, -6, -7, 9, -6, 14},
{-13, 3, 6, 5, 5, -4, -4, -7, -1, 1, 2, -8, -3, 6, 1, -3, -16, -3, 1, 2, 3, -7, -3, -4, 4, 3, 3, -4, 0, -3, -1, -3},
{-7, -1, -4, 5, 4, 16, 7, -2, -4, 5, -11, -1, -2, -5, -5, 2, 11, -3, 3, 3, -1, -5, -1, 1, -3, -2, 4, 9, 9, 8, 1, -5},
{6, 3, 0, 17, 19, 11, 0, -6, -1, -4, 2, -5, -3, -6, 3, -1, 12, 5, 2, -3, 2, 3, -3, 2, 2, 4, -11, -1, -2, -5, 1, -5},
{-17, 2, -2, 12, -3, -4, -5, -6, 2, 1, 1, -3, -3, -2, 3, 0, 3, -10, 2, -3, 2, 9, -1, -5, 5, 4, 5, 3, 3, 2, 0, -7},
{-15, -4, -4, 4, -5, 11, -11, -7, 5, -5, 2, -6, -3, 2, 5, 0, 3, -8, 4, -3, 2, 5, 9, 2, 3, 4, -6, 3, -2, -1, 1, 18},
{2, -12, 0, 15, -6, -3, 8, -5, -3, -4, 0, 3, -4, -6, 3, 2, 8, 6, 3, -5, 2, -1, 4, -2, 6, 1, -14, 0, -1, -5, 0, -3},
{-5, 0, 1, 12, 0, 12, 5, -4, -3, -17, -10, 23, -2, -5, 5, 8, 5, 0, 0, 6, -8, 12, 0, 8, 3, 6, -6, 6, -9, 8, 1, -2},
{11, -6, 2, 3, -6, -6, -13, 1, 13, 3, 1, 6, -5, -8, 5, 3, 3, -6, 4, -4, 0, 8, 6, 3, 6, 6, 5, 5, 1, 5, 1, -2},
{8, -9, -1, -2, -4, -1, 10, 6, 4, -6, -7, 7, -5, -8, 5, 6, 0, -2, 3, -4, -4, -1, 9, -3, 4, -8, -13, -2, 5, 7, -1, -7},
{5, -4, -3, -3, -5, -3, 9, 10, 7, -3, -1, 12, -1, -5, 9, 7, -20, 6, 2, -3, 1, -6, 8, 1, 5, -13, -15, -5, 1, 8, 5, -4},
{0, -13, -2, -8, -6, -6, -11, 13, 2, 4, -9, 9, -1, -9, 2, 8, 1, -3, 3, -6, -8, 1, 9, 1, 3, 1, 0, 6, 0, 8, 1, -1},
{-2, -12, 0, -4, -2, -4, 6, 8, -4, 6, -16, 9, 21, -7, -5, -9, -17, 5, 3, 4, -11, 17, 9, 5, -2, -11, -19, 8, -9, 12, -1, -6},
{1, -11, 0, -8, -3, -7, 3, 13, 0, -4, -12, 9, 1, -7, -2, 11, -13, -11, 3, -4, -16, 4, 6, -2, 3, -12, -14, 7, -14, 3, 2, -8},
{6, -4, -1, -8, -4, -4, -3, -7, 11, -5, 2, -1, 7, 7, -6, 2, 4, -18, 0, -3, 4, -8, 3, 1, -1, -5, -4, 1, 0, -11, -1, -2},
{-1, -13, -2, -6, 13, 26, -11, -7, 11, 6, 2, -5, 13, 6, -7, -1, 6, 7, 3, -4, 0, 2, 14, 5, -10, -20, -16, 6, -2, -6, -1, -5}},
/* say_lift */ {-69, -79, -36, 2, -110, 2, -68, 19, 2, -39, 37, -55, 31, -53, 18, 34, -90, 15, -112, 11, -7, -77, -13, -105, -46, -12, -19},
/* last */ {
{4, -7, 32, 11, 1, -1, -12, 4, 20, -16, 9, 9, 3, 2, -1, -7, -13, 2, -3, -1, 12, 14, -2, -12, -1, -12, -7, -14, 13, -4, -13, 8},
{6, 2, -10, -3, -1, -1, -11, 2, -4, -18, 5, -1, -1, -4, 1, -6, 0, 0, 1, -2, 8, -2, 1, -10, 1, -4, -1, -12, 11, -15, 7, 10},
{-11, -13, 12, 8, 0, 3, -16, 8, 5, -20, 5, 4, 0, 1, -12, 9, -10, 12, 0, 1, 3, 15, -4, -12, -2, 4, -4, 8, -7, 15, -2, -6},
{5, 2, -8, -1, -2, 1, -1, 1, -3, 3, 4, -1, 0, -1, 1, -2, -2, -1, 1, 0, 5, -7, 0, 11, 1, -1, 1, 10, -16, 20, 7, -3},
{-6, -7, 16, 0, -3, 0, 3, 3, -4, 4, -15, -4, 0, -5, -9, -6, 6, 1, -1, 1, -7, -5, -1, -12, 0, 3, 3, 17, -17, -9, -4, -6},
{2, 1, 25, -1, -1, 0, 5, -3, -1, 5, -5, 1, -1, 3, 3, 6, 1, -4, 0, 0, -5, -1, -2, 12, 0, 1, 0, -2, 18, -12, -22, -4},
{-8, 2, 5, 3, 4, -1, 4, -4, 11, 6, -14, 0, 1, 1, 2, -6, 4, 1, 0, 2, -11, 8, 4, -6, 0, 1, 2, -13, 2, -5, -16, 6},
{-13, -1, -12, 1, 14, 0, 8, -7, 2, 4, -13, 0, 4, 6, 5, 22, 2, -3, -2, 0, -12, 5, 3, 5, -2, -3, -2, -17, -16, -3, -10, 11}},
/* last_lift */ {-40, 1, -41, 37, -26, 11, -29, -47}};
