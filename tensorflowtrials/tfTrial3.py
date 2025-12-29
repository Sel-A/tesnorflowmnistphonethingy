#model imports
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import random
#camera imports
import requests
import cv2
from PIL import Image 
#camera's url
url = "http://10.152.126.111:8080/shot.jpg"
#loading dataset
fashion_mnist = tf.keras.datasets.mnist
(train_images, train_labels), (test_images, test_labels) = fashion_mnist.load_data()
#clothing classes
class_names = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
#printing data dimensions to help configure our flatten layer
print(train_images.shape)
#converting image values to values [0, 1] cuz why not
train_images = train_images/255.0
test_images = test_images/255.0
#inverts images
train_images = 1-train_images
test_images = 1-test_images
#making the model
model = tf.keras.Sequential([
        tf.keras.layers.Flatten(input_shape=(28, 28)), 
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

"""
#records the made predictions by the model on the test data
predictions = probability_model.predict(test_images)
#selects a random picture
random_val = random.randint(1,1000)
#prints out hte prediction for this image and displays the image
print(class_names[np.argmax(predictions[random_val])])
plt.figure()
plt.imshow(test_images[random_val])
plt.grid(False)
plt.show()
"""


#main camera loop
while True:
    #requests and store the captured image from the camera server
    image_request = requests.get(url)   
    #takes the image bytes and puts into numpy array for handling
    img_bytes = np.frombuffer(image_request.content, dtype=np.uint8)
    #decodes the bytes into rbg values, retaining dimensions
    img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
    cropped_img = img[470:(1450+1),232:(848+1)]

    #shows the image to user
    cv2.imshow("window", cropped_img)

    #PROBLEM AREA

    #converts to grayscale
    img_gscale = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2GRAY)
    #resizes the image for model compatibility
    img_resized = cv2.resize(img_gscale, (28,28),interpolation=cv2.INTER_AREA) 
    #converts to decimals 
    img_resized = img_resized/255.0
    #throws in a batch dimension to make data model compat
    img_resized = np.expand_dims(img_resized, axis=0)

    #PROBLEM AREA

    #makes a prediction and outputs to console
    prediction = probability_model.predict(img_resized)
    print(class_names[np.argmax(prediction)])
    
    #extracts from the batch
    a = img_resized[0]
    #rescales it again
    b = cv2.resize(a, (280,280), interpolation=cv2.INTER_NEAREST)
    #shows the data
    cv2.imshow("DIGIT", b.astype('uint8'))
    # Press Esc key to exit
    if cv2.waitKey(1) == 27:
        break

cv2.destroyAllWindows()