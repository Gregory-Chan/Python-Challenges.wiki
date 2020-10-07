# Python Challenges wiki
##  Convolutional Neural Network
`import tensorflow as tf
from tensorflow.keras.datasets import mnist
import matplotlib.pyplot as plt
import sklearn.datasets as skd
import numpy as np

tf.reset_default_graph()

(x_train, y_train), (x_test, y_test) = mnist.load_data() 
color_channels = 1
image_height = 28
image_width = 28
num_classes = 10

class CNN:
    def __init__(self, image_height, image_width, channels, num_channels):
        self.input_layer = tf.placeholder(dtype = tf.float32, shape = [None, image_height, image_width, channels])
        conv_layer_1 = tf.layers.conv2d(self.input_layer, filters = 32, kernel_size = [2, 2], activation = tf.nn.relu)
        pooling_layer_1 = tf.layers.max_pooling2d(conv_layer_1, pool_size=[2, 2], strides=2)
        conv_layer_2 = tf.layers.conv2d(pooling_layer_1, filters = 32, kernel_size = [2, 2], activation = tf.nn.relu)
        pooling_layer_2 = tf.layers.max_pooling2d(conv_layer_2, pool_size=[2, 2], strides=2)
        conv_layer_3 = tf.layers.conv2d(pooling_layer_2, filters = 32, kernel_size = [2, 2], activation = tf.nn.relu)
        pooling_layer_3 = tf.layers.max_pooling2d(conv_layer_3, pool_size=[2, 2], strides=2)
        flattened_pooling = tf.layers.flatten(pooling_layer_3)
        dense_layer = tf.layers.dense(flattened_pooling, 1024, activation = tf.nn.relu)
        dropout = tf.layers.dropout(dense_layer, rate = 0.2, training = True)
        outputs = tf.layers.dense(dropout, num_classes)
        
        self.choice = tf.argmax(outputs, axis=1)
        self.probability = tf.nn.softmax(outputs) 
        self.labels = tf.placeholder(dtype=tf.float32, name="labels")
        self.accuracy, self.accuracy_op = tf.metrics.accuracy(self.labels, self.choice) 
        one_hot_labels = tf.one_hot(indices=tf.cast(self.labels, dtype=tf.int32), depth=num_classes)     
        self.loss = tf.losses.softmax_cross_entropy(onehot_labels=one_hot_labels, logits=outputs) 
        optimizer = tf.train.GradientDescentOptimizer(learning_rate=1e-3)
        self.train_operation = optimizer.minimize(loss=self.loss, global_step=tf.train.get_global_step())       

steps = 50000
batch_size = 256

test_img = x_test[1000]
plt.imshow(test_img)
plt.show()
test_img = test_img.reshape(-1, 28, 28, 1) 

num_classes = 10
x_train = x_train.reshape(-1,image_height, image_width,1)
cnn = CNN(image_height, image_width, color_channels, num_classes)
test_img = test_img.reshape(-1,28,28,1)

with tf.Session() as sess:
    sess.run(tf.global_variables_initializer())
    sess.run(tf.local_variables_initializer())
    step = 0
    while step < steps:
        print(sess.run((cnn.train_operation, cnn.accuracy_op), feed_dict = {cnn.input_layer:x_train[step:step+batch_size], cnn.labels:y_train[step:step+batch_size]}))
        step += batch_size
        
    print(sess.run(cnn.choice, feed_dict = {cnn.input_layer:test_img}))
`

This is the 