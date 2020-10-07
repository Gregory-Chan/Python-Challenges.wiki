# Python Challenges wiki
##  Convolutional Neural Network
This program Takes images of 50000 hand drawn numbers and uses that data to learn how numbers are written through a 3 layer neural network. Finally we test the program by giving it a photo of a number and asking for the program to tell us what the number is. 

The code to this program can be found [here.](https://github.com/Gregory-Chan/Python-Challenges/blob/master/AI%20Course/Convolutional%20Neural%20Network)

## Reinforced Learning
This program trains a model to be able to play a simple game. It does this first by randomly moving through the environment to get observations and rewards then, a policy gradient algorithm is used that records gameplay over the training period, then runs the results of the actions chosen through a neural network, making successful actions that have resulted in a reward more likely, and unsuccessful actions less likely. In order to determine how successful an action was, the policy gradient algorithm evaluates each action based on how many rewards were gained after it was performed during the training episode. Additionally a discount factor is applied to rewards that scales rewards down over time so that early actions that didn't end the game gain more rewards and actions later in the training episode gain less points as the later actions likely resulted in the game to end. Every few games the gradient will be applied to improve the model. Finally after training, the model is tested to see how the model has learned.

The code to this program can be found [here.](https://github.com/Gregory-Chan/Python-Challenges/blob/master/AI%20Course/Reinforced%20Learning)