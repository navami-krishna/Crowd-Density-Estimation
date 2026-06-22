import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Input, Dropout
from tensorflow.keras.optimizers import Adam

def create_simple_crowd_model(input_shape=(224, 224, 3)):
    """
    Simple CNN for crowd counting (regression).
    For real density estimation, use CSRNet / MCNN style architectures.
    """
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(256, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='linear')  # Predict count
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss='mse',
        metrics=['mae']
    )
    return model

def create_density_model(input_shape=(224, 224, 3)):
    """
    Very basic density map model (outputs a downsampled density map).
    """
    inputs = Input(shape=input_shape)
    x = Conv2D(32, (3,3), activation='relu', padding='same')(inputs)
    x = MaxPooling2D((2,2))(x)
    x = Conv2D(64, (3,3), activation='relu', padding='same')(x)
    x = MaxPooling2D((2,2))(x)
    x = Conv2D(128, (3,3), activation='relu', padding='same')(x)
    x = Conv2D(1, (1,1), activation='relu', padding='same')(x)  # Density map output
    
    model = Model(inputs, x)
    model.compile(optimizer=Adam(1e-4), loss='mse')
    return model

if __name__ == "__main__":
    model = create_simple_crowd_model()
    model.summary()