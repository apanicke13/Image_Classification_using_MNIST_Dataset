
# coding: utf-8

# In[4]:


import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from tensorflow.keras.datasets import mnist


# In[5]:


(x_train, y_train), (x_test, y_test) = mnist.load_data()


# In[6]:


np.array(y_train)


# In[7]:


np.array(y_train).reshape(-1, 1)


# In[8]:


labels_train = np.array(y_train).reshape(-1, 1)


# In[9]:


labels_test = np.array(y_test).reshape(-1, 1)


# In[10]:


onehot = OneHotEncoder()
onehot.fit(labels_train)
labels_train = onehot.transform(labels_train)
labels_test = onehot.transform(labels_test)


# In[11]:


labels_train = labels_train.toarray()


# In[12]:


labels_test = labels_test.toarray()


# In[14]:


image_train = np.array(x_train).reshape(60000, (28 * 28))/255
image_test = np.array(x_test).reshape(10000, (28 * 28))/255


# In[16]:


image_train = np.array(x_train).reshape(60000, 28, 28, 1)/255
image_test = np.array(x_test).reshape(10000, 28, 28, 1)/255


# In[18]:


from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout


# In[21]:


# BUILDING SEQUENTIAL MODEL
model = Sequential()
model.add(Conv2D(32, (3, 3), activation = 'relu', input_shape = (28, 28, 1), padding = 'same'))
model.add(MaxPooling2D(pool_size = (2, 2)))
model.add(Conv2D(64, (3, 3), activation = 'relu', padding = 'same'))
model.add(MaxPooling2D(pool_size = (2, 2)))
model.add(Conv2D(32, (3, 3), activation = 'relu', padding = 'same'))
model.add(MaxPooling2D(pool_size = (2, 2)))

model.add(Flatten())

model.add(Dense(128, activation = 'relu'))
model.add(Dropout(0.2))
model.add(Dense(64, activation = 'relu'))
model.add(Dropout(0.3))
model.add(Dense(32, activation = 'relu'))
model.add(Dropout(0.2))
model.add(Dense(10, activation = 'softmax'))

model.summary()

model.compile(loss = 'categorical_crossentropy', optimizer = 'adam', metrics = ['accuracy'])


# In[24]:


# FUNCTIONL MODEL

from tensorflow.keras.layers import Input
from tensorflow.keras.models import Model

input = Input(shape = (28,28,1))
conv1 = Conv2D(32, (3, 3), activation = 'relu', input_shape = (28, 28, 1), padding = 'same')(input)
pool1 = MaxPooling2D(pool_size = (2, 2))(conv1)
conv2 = Conv2D(64, (3, 3), activation = 'relu', padding = 'same')(pool1)
pool2 = MaxPooling2D(pool_size = (2, 2))(conv2)
conv3 = Conv2D(32, (3, 3), activation = 'relu', padding = 'same')(pool2)
pool3 = MaxPooling2D(pool_size = (2, 2))(conv3)

flat1 = Flatten()(pool3)

dense1 = Dense(128, activation = 'relu')(flat1)
drop1 = Dropout(0.2)(dense1)
dense2 = Dense(64, activation = 'relu')(drop1)
drop2 = Dropout(0.3)(dense2)
dense3 = Dense(32, activation = 'relu')(drop2)
drop3 = Dropout(0.2)(dense3)
dense4 = Dense(10, activation = 'softmax')(drop3)

model = Model(inputs = input, outputs = dense4)
model.summary()

model.compile(loss = 'categorical_crossentropy', optimizer = 'adam', metrics = ['accuracy'])


# In[27]:


model.fit(image_train, labels_train, validation_data = [image_test, labels_test], epochs = 10, batch_size = 1000, verbose = 1)


# In[28]:


from tensorflow.keras.models import model_from_json
model_json = model.to_json()

with open("model.json","w") as json_file:
    json_file.write(model_json)
    
    model.save_weights('model.h5')


# In[29]:


json_file = open('model.json','r')
loaded_model_json = json_file.read()
json_file.close()
loaded_model = model_from_json(loaded_model_json)


# In[30]:


loaded_model.summary()


# In[32]:


p = loaded_model.predict(image_test)


# In[33]:


labels_predicted = np.argmax(p, 1)


# In[34]:


pd.crosstab(np.argmax(labels_test, axis = 1), labels_predicted)


# In[47]:


import matplotlib.pyplot as plt

ind = 788
sample_image = image_test[ind,:,:,:]

pixels = sample_image.reshape((28,28))
plt.imshow(pixels, cmap = 'gray')


# In[48]:


labels_predicted[ind]

