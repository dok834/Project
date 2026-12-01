                  Can a neural network's own confidence notice simulated bit flips?

Student research project for Architecture of Computers
Author: Bilal Asrorov, ID 81238, group 4



About the project:
I trained a small neural network (64-32-10, float32) that recognises handwritten digits. After that i flip one bit inside the result of the first layer and check:
 


which bits (sign, exponent, mantissa) change the answer of the network
if the network's own confidence notices the error
if a Freivalds style check of the matrix multiplication notices the error
how much extra time each check takes
The errors are simulated in the program. Nothing is changed in the real hardware.


How to run it?
Install Node.js from nodejs.org. You dont need any other packages.
Open a terminal in this folder and write: node experiment.js
                                


