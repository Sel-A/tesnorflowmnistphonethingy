#tensorflow import
import tensorflow as tf
#helping imports
import numpy as np
import matplotlib.pyplot as plt
import random

#loading dataset
fashion_mnist = tf.keras.datasets.fashion_mnist
(train_images, train_labels), (test_images, test_labels) = fashion_mnist.load_data()
#clothing classes
class_names = ["tshirt", "pants", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "shoe"]
#printing data dimensions to help configure our flatten layer
print(train_images.shape)
#converting image values to values [0, 1] cuz why not
train_images = train_images/255.0
test_images = test_images/255.0
"""
#making the model
model = tf.keras.Sequential([
        tf.keras.layers.Flatten(input_shape=(28,28)),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(10)
])
#sets up the training
model.compile(optimizer='adam',
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])

#trains/fits the model to the training data
model.fit(train_images,train_labels,epochs=10)
#evaluating the performance of the model
test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=1)
#converts the outputs of the model to probabilities of 
# the likely hood of this article of clothing being 
# one specific article of clothing
probability_model = tf.keras.Sequential([model,tf.keras.layers.Softmax()])
#records the made predictions by the model on the test data
predictions = probability_model.predict(test_images)
"""
predictions = tf.keras.models.load_model("mnistmodel.keras").predict(test_images)

#selects a random picture
random_val = random.randint(1,1000)
#prints out hte prediction for this image and displays the image
print(class_names[np.argmax(predictions[random_val])])
plt.figure()
plt.imshow(test_images[random_val])
plt.grid(False)
plt.show()
#probability_model.save("mnistmodel.keras")