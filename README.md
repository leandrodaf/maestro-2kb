# Maestro 2KB

![The bench of Maestro 2KB](preview.png)

A circuit made with [Protobench](https://github.com/3dneweraai/protobench), which runs it with its firmware on an emulated Arduino Uno.

- **To see it run:** [Open in Protobench](https://protobench.3dneweraai.com/p/?leandrodaf/maestro-2kb), in a browser, with nothing to install.
- **To open it:** in Protobench, open `leandrodaf/maestro-2kb`.
- **License:** [CERN-OHL-P-2.0](https://spdx.org/licenses/CERN-OHL-P-2.0.html). Anyone may use, study, change and share it.
- **Made by:** 3D New Era AI

![The schematic of Maestro 2KB](schematic.svg)

| File | What it is |
| --- | --- |
| `project.json` | The parts and the wires |
| `maestro.hex` | The program, compiled |
| `schematic.svg` | The circuit, as a schematic |
| `maestro.c` | What the program was made from |

## What to buy

| How many | What | For |
| ---: | --- | --- |
| 1 | Arduino Uno R3, with its USB cable |  |
| 1 | Breadboard, 400 points |  |
| 1 | Membrane keypad 4 × 4 | Play here (KP1) |
| 1 | OLED display 128 × 64, I²C (SSD1306) | Display (OLED1) |
| 1 | Potentiometer 10 kΩ | Heat (R1) |
| 3 | Push button | More (S1), Less (S2), Next (S3) |
| 1 | Resistor 100 Ω | R2 |
| 1 | Passive buzzer | B1 |
| 1 | Resistor 470 Ω | R3 |
| 1 | Light stick, 8 × WS2812B | Attention (PX1) |
| 31 | Jumper wires, male to male | 4 black, 3 red, 3 yellow, 3 blue, 2 green, 2 purple, 2 orange, 2 teal, 2 pink, for Play here (KP1) |
| 4 | Jumper wires, male to female | for Display (OLED1) |

[Where to buy](https://protobench.3dneweraai.com/shop/#uno=1&breadboard=1&keypad=1&oled=1&potentiometer:10%20k%CE%A9=1&button=3&resistor:100%20%CE%A9=1&passive_buzzer=1&resistor:470%20%CE%A9=1&ws2812=1&jumper:male-male=31&jumper:male-female=4): a page with this list, and the stores that have each thing.

## How to wire it

| Part | Leg | Goes in | Joined to |
| --- | --- | --- | --- |
| **Play here (KP1)** Membrane keypad 4 × 4 | R1 | hole g10 | pin D2 |
|  | R2 | hole g11 | pin D3 |
|  | R3 | hole g12 | pin D4 |
|  | R4 | hole g13 | pin D5 |
|  | C1 | hole g14 | pin D7 |
|  | C2 | hole g15 | pin D8 |
|  | C3 | hole g16 | pin D10 |
|  | C4 | hole g17 | pin D11 |
| **Display (OLED1)** OLED display 128 × 64, I²C (SSD1306) | GND | hole d5 | GND |
|  | VCC | hole d4 | 5V |
|  | SCL | hole d3 | pin A5 |
|  | SDA | hole d2 | pin A4 |
| **Heat (R1)** Potentiometer 10 kΩ | 1 | hole b5 | GND |
|  | OUT | hole b6 | pin A0 |
|  | 2 | hole b7 | 5V |
| **More (S1)** Push button | leg 1 | hole f9 | pin A1 |
|  | leg 2 | hole e9 | GND |
| **Less (S2)** Push button | leg 1 | hole f5 | pin A2 |
|  | leg 2 | hole e5 | GND |
| **Next (S3)** Push button | leg 1 | hole e25 | pin D12 |
|  | leg 2 | hole f25 | GND |
| **R2** Resistor 100 Ω | leg 1 | hole f18 | pin D9 |
|  | leg 2 | hole f22 | B1 + |
| **B1** Passive buzzer | + (long leg) | hole j22 | R2 leg 2 |
|  | − (short leg) | hole j25 | GND |
| **R3** Resistor 470 Ω | leg 1 | hole d12 | pin D6 |
|  | leg 2 | hole d8 | Attention (PX1) DIN |
| **Attention (PX1)** Light stick, 8 × WS2812B | VCC | hole a7 | 5V |
|  | DIN | hole a8 | R3 leg 2 |
|  | GND | hole a9 | GND |

| Wire from | To | Color |
| --- | --- | --- |
| pin D2 | hole j10 | yellow |
| pin D3 | hole j11 | blue |
| pin D4 | hole j12 | green |
| pin D5 | hole j13 | purple |
| pin D6 | hole e12 | orange |
| pin D7 | hole j14 | teal |
| pin D8 | hole j15 | pink |
| pin D9 | hole j18 | yellow |
| pin D10 | hole j16 | blue |
| pin D11 | hole j17 | green |
| pin D12 | hole d25 | purple |
| pin A0 | hole d6 | orange |
| pin A1 | hole g9 | teal |
| pin A2 | hole g5 | pink |
| pin A4 | hole e2 | yellow |
| pin A5 | hole e3 | blue |
| GND | − rail beside row a, column 1 | black |
| hole a5 | − rail beside row a, column 6 | black |
| hole b9 | − rail beside row a, column 18 | black |
| hole g25 | − rail beside row a, column 25 | black |
| 5V | + rail beside row a, column 1 | red |
| hole e4 | + rail beside row a, column 6 | red |
| hole d7 | + rail beside row a, column 18 | red |
