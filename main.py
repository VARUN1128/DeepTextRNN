

```python
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, LSTM, Bidirectional, Dense
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load dataset
vocab_size = 10000
maxlen = 200
(x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=vocab_size)
x_train = pad_sequences(x_train, maxlen=maxlen)
x_test = pad_sequences(x_test, maxlen=maxlen)

def build_model(model_type='rnn'):
    model = Sequential()
    model.add(Embedding(input_dim=vocab_size, output_dim=128, input_length=maxlen))

    if model_type == 'rnn':
        model.add(SimpleRNN(64))
    elif model_type == 'lstm':
        model.add(LSTM(64))
    elif model_type == 'bilstm':
        model.add(Bidirectional(LSTM(64)))

    model.add(Dense(1, activation='sigmoid'))
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

# Train all three models
for mtype in ['rnn', 'lstm', 'bilstm']:
    print(f"\nTraining {mtype.upper()} model...")
    model = build_model(model_type=mtype)
    model.fit(x_train, y_train, epochs=3, batch_size=128, validation_split=0.2)
    model.save(f'models/{mtype}_model.h5')
