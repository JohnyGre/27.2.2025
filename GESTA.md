# Skúška gest vo Windows

Rozbaľ ZIP a spusti TEST_GESTA.cmd. Vyžaduje Python v PATH a pri prvom spustení internet. Vytvorí samostatné prostredie .gesta a stiahne model Google MediaPipe do .johny-gesta v profile používateľa. Obraz spracúva lokálne. Zvoľ 0 alebo pri USB kamere skús 1. Ukončenie cez Esc alebo Q.

Skúška neovláda myš. Postav sa čelom k svetlu. Ukáž jednu ruku vrátane zápästia. Skús desaťkrát ukazovák hore a potom V. Sleduj skóre a počítadlo V. Skús aj otvorenú dlaň a druhú ruku. Počítadlo má vtedy stáť. Pri výpadku, dvoch rukách alebo nízkom skóre treba znova ukázať ukazovák.

## Voliteľné ovládanie v asistentovi

V prostredí s nainštalovanými závislosťami pôvodného asistenta a MediaPipe Tasks spusti python main.py --gesta. Tento režim už ovláda myš. Pôvodný režim bez prepínača ostáva nezmenený. Nepúšťaj obe aplikácie naraz.

V okne AirCursor podrž ukazovák hore a stlač A postupne v štyroch pohodlných polohách ruky v obraze (vľavo hore, vpravo hore, vľavo dole, vpravo dole). R obnoví kalibráciu. Používa samostatný calibration_gesta.json. Pri zmene kamery zopakuj kalibráciu.

Ukazovák hore posúva kurzor. Po zastavení na cieli prejdi priamo na V na aspoň 450 ms pre jeden ľavý klik. Pri V je potrebné skóre aspoň 80 % a minimálne tri snímky. V2 pri None alebo Pointing_Up overuje aj vystretie ukazováka podľa 3D bodov a po 180 ms stabilného tvaru umožní pohyb aj pri nižšom skóre. Riadok AI uvádza pôvodný výsledok modelu. Riadok Akcia ukazuje rozhodnutie programu. Tvar past zastaví pohyb. Ostatné gestá pohyb zastavia. Tlačidlom Kurzor OFF vypneš sledovanie. Pôvodné hlasové funkcie môžu používať sieť.

Model a dokumentácia https://ai.google.dev/edge/mediapipe/solutions/vision/gesture_recognizer
