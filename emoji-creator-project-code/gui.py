import tkinter as tk
from tkinter import Label, Button
from PIL import Image, ImageTk

import numpy as np
import cv2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ------------------ MODEL LOAD ------------------
emotion_model = Sequential()
emotion_model.add(Conv2D(32, (3,3), activation='relu', input_shape=(48,48,1)))
emotion_model.add(Conv2D(64, (3,3), activation='relu'))
emotion_model.add(MaxPooling2D((2,2)))
emotion_model.add(Dropout(0.25))

emotion_model.add(Conv2D(128, (3,3), activation='relu'))
emotion_model.add(MaxPooling2D((2,2)))
emotion_model.add(Conv2D(128, (3,3), activation='relu'))
emotion_model.add(MaxPooling2D((2,2)))
emotion_model.add(Dropout(0.25))

emotion_model.add(Flatten())
emotion_model.add(Dense(1024, activation='relu'))
emotion_model.add(Dropout(0.5))
emotion_model.add(Dense(7, activation='softmax'))

# ✅ Load your saved weights
emotion_model.load_weights('emotion_model.h5')

emotion_dict = {
    0: "Angry", 1: "Disgusted", 2: "Fearful",
    3: "Happy", 4: "Neutral", 5: "Sad", 6: "Surprised"
}

emoji_dist = {
    0: "./emojis/angry.png",
    1: "./emojis/disgusted.png",
    2: "./emojis/fearful.png",
    3: "./emojis/happy.png",
    4: "./emojis/neutral.png",
    5: "./emojis/sad.png",
    6: "./emojis/surprised.png"
}

# ------------------ CAMERA OPEN ------------------
cap1 = cv2.VideoCapture(0)

show_text = [0]

# ------------------ VIDEO FEED FUNCTION ------------------
def show_vid():
    ret, frame1 = cap1.read()
    frame1 = cv2.resize(frame1, (600, 500))

    bounding_box = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    gray_frame = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)

    num_faces = bounding_box.detectMultiScale(gray_frame, 1.3, 5)

    for (x, y, w, h) in num_faces:
        roi = gray_frame[y:y+h, x:x+w]
        roi = cv2.resize(roi, (48, 48))
        roi = np.expand_dims(np.expand_dims(roi, -1), 0)
        prediction = emotion_model.predict(roi)
        show_text[0] = int(np.argmax(prediction))

    img = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(frame1, cv2.COLOR_BGR2RGB)))
    lmain.configure(image=img)
    lmain.imgtk = img

    lmain.after(10, show_vid)

# ------------------ EMOJI UPDATE FUNCTION ------------------
def show_vid2():
    frame2 = cv2.imread(emoji_dist[show_text[0]])
    frame2 = cv2.resize(frame2, (300, 300))

    img2 = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(frame2, cv2.COLOR_BGR2RGB)))
    lmain2.configure(image=img2)
    lmain2.imgtk2 = img2

    lmain3.configure(text=emotion_dict[show_text[0]], font=('arial', 35, 'bold'))

    lmain2.after(10, show_vid2)

# ------------------ GUI DESIGN ------------------
root = tk.Tk()
root.title("Photo To Emoji")
root.geometry("1400x900+100+10")
root.configure(bg='black')

lmain = Label(root, bg='black')
lmain.place(x=50, y=200)

lmain2 = Label(root, bg='black')
lmain2.place(x=900, y=350)

lmain3 = Label(root, bg='black', fg='white')
lmain3.place(x=950, y=250)

Button(root, text="Quit", command=root.destroy, font=("arial", 25, "bold"), fg="red").pack(side="bottom")

show_vid()
show_vid2()

root.mainloop()
