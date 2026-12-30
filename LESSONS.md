# Lessons

Eight problems from the development of this project: how each was noticed, what caused it, how it was solved.

**1. The sound of the hit comes 13 ms after the picture.**
*Noticed:* on slow-motion video the loudest sound came 13 ms after the frame with the ball on the strings, every time, with a spread of only 2–3 ms.
*Cause:* sound needs 13 ms for the 4.5 m from the player to the camera.
*Solution:* subtract the delay. Sound became the most exact signal for the contact, although a first test had judged it useless. That test had
used a swing without a ball. (D7)

**2. Slow-motion exports had silently lost frames.**
*Noticed:* two 120 and 240 fps recordings arrived as 30 fps files. Compared with the originals, 23% and 54% of the frames were missing.
*Cause:* the phone had exported a finished slow-motion film, not the recording.
*Solution:* use only unmodified originals and check the frame rate of every new file first. (D13)

**3. Every jump into a trimmed video landed 16 frames off.**
*Noticed:* by accident, in a 20 s test clip: one forehand was missing and the contact frames were 14 frames off.
*Cause:* a video cut without re-encoding keeps hidden frames before its start. The file lists 618 frames, the decoder returns 602.
*Solution:* skip the frames marked as hidden when reading the timestamps. The error had been there from the beginning. (D10)

**4. The server was three times slower than a laptop.**
*Noticed:* the first analysis online took 148 s for a 20 s clip, 45 s on the laptop. Every step was then timed on the server.
*Cause:* the machine shows 64 CPUs, the container may use 8. The model runtime started 64 threads, which blocked each other.
*Solution:* read the CPU limit of the container and start 8 threads: 35 s. (R16)

**5. The daily limit could be avoided with a made-up header.**
*Noticed:* in a test that sent a false address on purpose.
*Cause:* the visitor's address was read from the start of the `X-Forwarded-For` header, and the visitor can write that part.
*Solution:* read the end of the header, which the proxy adds itself. (D20)

**6. The skeleton followed a player on another court.**
*Noticed:* on a sheet with all contact frames, the first four showed the skeleton on somebody else, for about 700 frames.
*Cause:* the player was not in the picture at the start. The tracker took the largest person it saw and stayed with that person.
*Solution:* only people at least half as large as the largest one can be the player. A test repeats the case. (D12)

**7. In edited videos the sound is late.**
*Noticed:* in a video of professional players every contact was shown about 8 frames after the hit.
*Cause:* in edited, re-uploaded videos the sound was 50–180 ms late, and the sound decided the frame.
*Solution:* the picture checks the sound: is the ball on the racket at that moment? Several shots must agree before anything is moved.
In three of five such videos the correct frames went from 0–5% to 85–95%; in the other two most contacts are still late. (R17)

**8. A new rule cost two real hits, and nobody noticed at first.**
*Noticed:* while checking the numbers for the README. The notes said 90 of 90 forehands at night, the program found 88.
*Cause:* a rule removes practice swings, in which no ball is seen. It looked for the ball only right of the wrist, where it is at contact. In
two real hits it was seen only on the left, before and after the hit. After adding the rule, only the daylight videos had been tested again.
*Solution:* a ball on the left counts too, if it is seen in two pictures: 90 of 90 again. And one command now repeats the whole analysis on all videos in minutes, and it runs after every new rule. (R18)
