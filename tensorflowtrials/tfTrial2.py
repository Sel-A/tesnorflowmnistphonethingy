import requests
import cv2
import numpy as np
from PIL import Image 

#camera's server address
url = "http://192.168.12.142:8080/shot.jpg"

#main camera loop
while True:
    """
    #gets and stores the image
    image_request = requests.get(url)    
    img_bytes = np.frombuffer(image_request.content, dtype=np.uint8)
    img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
    print(img.shape)
    """
    #requests and store the captured image from the camera server
    image_request = requests.get(url)   
    #takes the image bytes and puts into numpy array for handling
    img_bytes = np.frombuffer(image_request.content, dtype=np.uint8)
    #decodes the bytes into rbg values, retaining dimensions
    img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)

    width = 1920
    height = 1080    
    cropped_width =  980
    cropped_height = 616 

    cropped_img = img[470:(1450+1),232:(848+1)]
    #shows the image to user
    cv2.imshow("window", cropped_img)
    #converts to grayscale
    img_gscale = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    print(img_gscale.shape)
    #resizes the image for model compatibility
    img_resized = cv2.resize(img_gscale, (28,28))
    #converts to decimals 
    #img_resized = img_resized/255.0
    
    #throws in a batch dimension to make data model compat
    img_resized = np.expand_dims(img_resized, axis=0)
    """
    # ***MODEL PREDICTION HAPPENS HERE***
    
    #extracts from the batch
    a = img_resized[0]
    #rescales it again
    b = cv2.resize(a, (280,280), interpolation=cv2.INTER_NEAREST)
    #shows the data
    cv2.imshow("DIGIT", b.astype('uint8'))
    """
    # Press Esc key to exit
    if cv2.waitKey(1) == 27:
        break



cv2.destroyAllWindows()