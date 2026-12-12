# Import Necessary Libraries
import tensorflow as tf
import numpy as np


def Conv_Block(inputs, model_width, kernel):
    # 2D Convolutional Block
    x = tf.keras.layers.Conv2D(model_width, kernel, padding='same')(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation('relu')(x)

    return x


def trans_conv2D(inputs, model_width):
    # 2D Transposed Convolutional Block, used instead of UpSampling
    x = tf.keras.layers.Conv2DTranspose(model_width, (2, 2), strides=(2, 2), padding='same')(inputs)  # Stride = 2, Kernel Size = 2
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation('relu')(x)

    return x


def Concat_Block(input1, *argv):
    # Concatenation Block from the Keras Library
    cat = input1
    for arg in range(0, len(argv)):
        cat = tf.keras.layers.concatenate([cat, argv[arg]], axis=-1)

    return cat


def upConv_Block(inputs):
    # 2D UpSampling Block
    up = tf.keras.layers.UpSampling2D(size=(2, 2))(inputs)

    return up


def Feature_Extraction_Block(inputs, model_width, feature_number):
    # Feature Extraction Block for the AutoEncoder Mode
    shape = inputs.shape
    latent = tf.keras.layers.Flatten()(inputs)
    latent = tf.keras.layers.Dense(feature_number, name='features')(latent)
    latent = tf.keras.layers.Dense(model_width * shape[1] * shape[2])(latent)
    latent = tf.keras.layers.Reshape((shape[1], shape[2], model_width))(latent)

    return latent


def dense_block(x, num_filters, kernel_size, num_layers):
    for _ in range(num_layers):
        cb = Conv_Block(x, num_filters, kernel_size)
        cb = Conv_Block(cb, num_filters, kernel_size)
        x = tf.keras.layers.concatenate([x, cb], axis=-1)

    return x


class BCDUNet_with_Pretrained_Encoder:
    def __init__(self, length, width, model_width, problem_type='Regression', output_nums=1, ds=0, ae=0, lstm=0,
                 dense_loop=1, feature_number=1024, is_transconv=True):
        # length: Input Signal Length
        # width: Input Image Width (y-dim) [Normally same as the x-dim i.e., Square shape]
        # model_width: Width of the Input Layer of the Model
        # problem_type: Classification (Binary or Multiclass) or Regression
        # output_nums: Output Classes (Classification Mode) or Features (Regression Mode)
        # ds: Checks where Deep Supervision is active or not, either 0 or 1 [Default value set as 0]
        # ae: Enables or diables the AutoEncoder Mode, either 0 or 1 [Default value set as 0]
        # lstm: Checks where Bidirectional LSTM is active or not, either 0 or 1 [Default value set as 0]
        # dense_loop: Number of Dense Block in the most bottom layers (1 and 3 are defaults for the BCDUNet's latent layer)
        # feature_number: Number of Features or Embeddings to be extracted from the AutoEncoder in the A_E Mode
        # is_transconv: (TRUE - Transposed Convolution, FALSE - UpSampling) in the Encoder Layer
        self.length = length
        self.width = width
        self.model_width = model_width
        self.problem_type = problem_type
        self.output_nums = output_nums
        self.D_S = ds
        self.A_E = ae
        self.LSTM = lstm
        self.dense_loop = dense_loop
        self.feature_number = feature_number
        self.is_transconv = is_transconv

    def DenseNet201_BCDUNet(self):
        # Variable 2D BCDUNet Model Design
        if self.length == 0:
            raise ValueError("Please Check the Values of the Input Parameters!")

        convs = {}
        levels = []

        # Encoding
        inputs = tf.keras.Input((self.length, self.width, 3))

        Base_Model = tf.keras.applications.densenet.DenseNet201(include_top=False, weights='imagenet', input_tensor=inputs)
        Base_Model.trainable = True  # True: Fully Trainable (Except non-trainable Params); False: Trainable only in the Top Dense Layer

        '''Encoder'''
        # Encoder Level 1
        layers = Base_Model.layers
        conv = layers[0].output  # 224*224*3
        conv = Conv_Block(conv, self.model_width * (2 ** 0), (3, 3))
        convs["conv1"] = Conv_Block(conv, self.model_width * (2 ** 0), (3, 3))  # 224*224*32
        # Encoder Level 2
        convs["conv2"] = Base_Model.get_layer('conv1/relu').output  # 112*112*64
        # Encoder Level 3
        conv = Base_Model.get_layer('pool2_relu').output  # 56*56*256
        conv = Conv_Block(conv, self.model_width * (2 ** 2), (3, 3))
        convs["conv3"] = Conv_Block(conv, self.model_width * (2 ** 2), (3, 3))  # 56*56*128
        # Encoder Level 4
        conv = Base_Model.get_layer('pool3_relu').output  # 28*28*512
        conv = Conv_Block(conv, self.model_width * (2 ** 3), (3, 3))
        convs["conv4"] = Conv_Block(conv, self.model_width * (2 ** 3), (3, 3))  # 28*28*256
        # Encoder Level 5
        conv = Base_Model.get_layer('pool4_relu').output  # 14*14*1792
        conv = Conv_Block(conv, self.model_width * (2 ** 4), (3, 3))
        convs["conv5"] = Conv_Block(conv, self.model_width * (2 ** 4), (3, 3))  # 14*14*512

        '''Bottom Layer'''
        bottom = Base_Model.get_layer('relu').output  # 7*7*1920
        # Dense Block
        conv = dense_block(bottom, self.model_width * (2 ** 5), (3, 3), self.dense_loop - 1)
        conv = Conv_Block(conv, self.model_width * (2 ** 5), (3, 3))
        conv = Conv_Block(conv, self.model_width * (2 ** 5), (3, 3))  # 7*7*1024

        # Feature Extractor for the AutoEncoder Mode
        if self.A_E == 1:
            # Collect Latent Features or Embeddings from AutoEncoders
            conv = Feature_Extraction_Block(conv, self.model_width * (2 ** 5), self.feature_number)

        '''Decoder'''
        deconv = conv
        # Decoder Level 5
        skip_connection = convs["conv5"]
        if self.D_S == 1:
            # For Deep Supervision
            level = tf.keras.layers.Conv2D(1, (1, 1), name='level5')(deconv)
            levels.append(level)
        if self.is_transconv:
            deconv = trans_conv2D(deconv, self.model_width * (2 ** 4))
        elif not self.is_transconv:
            deconv = upConv_Block(deconv)
        if self.LSTM == 1:
            x1 = tf.keras.layers.Reshape(target_shape=(1, 14, 14, self.model_width * (2 ** 4)))(skip_connection)
            x2 = tf.keras.layers.Reshape(target_shape=(1, 14, 14, self.model_width * (2 ** 4)))(deconv)
            merge = tf.keras.layers.concatenate([x1, x2], axis=-1)
            deconv = tf.keras.layers.ConvLSTM2D(filters=self.model_width * (2 ** 3), kernel_size=(3, 3), padding='same', return_sequences=False, go_backwards=True, kernel_initializer='he_normal')(merge)
        deconv = Conv_Block(deconv, self.model_width * (2 ** 4), (3, 3))
        deconv = Conv_Block(deconv, self.model_width * (2 ** 4), (3, 3))
        # Decoder Level 4
        skip_connection = convs["conv4"]
        if self.D_S == 1:
            # For Deep Supervision
            level = tf.keras.layers.Conv2D(1, (1, 1), name='level4')(deconv)
            levels.append(level)
        if self.is_transconv:
            deconv = trans_conv2D(deconv, self.model_width * (2 ** 3))
        elif not self.is_transconv:
            deconv = upConv_Block(deconv)
        if self.LSTM == 1:
            x1 = tf.keras.layers.Reshape(target_shape=(1, 28, 28, self.model_width * (2 ** 3)))(skip_connection)
            x2 = tf.keras.layers.Reshape(target_shape=(1, 28, 28, self.model_width * (2 ** 3)))(deconv)
            merge = tf.keras.layers.concatenate([x1, x2], axis=-1)
            deconv = tf.keras.layers.ConvLSTM2D(filters=self.model_width * (2 ** 2), kernel_size=(3, 3), padding='same', return_sequences=False, go_backwards=True, kernel_initializer='he_normal')(merge)
        deconv = Conv_Block(deconv, self.model_width * (2 ** 3), (3, 3))
        deconv = Conv_Block(deconv, self.model_width * (2 ** 3), (3, 3))
        # Decoder Level 3
        skip_connection = convs["conv3"]
        if self.D_S == 1:
            # For Deep Supervision
            level = tf.keras.layers.Conv2D(1, (1, 1), name='level3')(deconv)
            levels.append(level)
        if self.is_transconv:
            deconv = trans_conv2D(deconv, self.model_width * (2 ** 2))
        elif not self.is_transconv:
            deconv = upConv_Block(deconv)
        if self.LSTM == 1:
            x1 = tf.keras.layers.Reshape(target_shape=(1, 56, 56, self.model_width * (2 ** 2)))(skip_connection)
            x2 = tf.keras.layers.Reshape(target_shape=(1, 56, 56, self.model_width * (2 ** 2)))(deconv)
            merge = tf.keras.layers.concatenate([x1, x2], axis=-1)
            deconv = tf.keras.layers.ConvLSTM2D(filters=self.model_width * (2 ** 1), kernel_size=(3, 3), padding='same', return_sequences=False, go_backwards=True, kernel_initializer='he_normal')(merge)
        deconv = Conv_Block(deconv, self.model_width * (2 ** 2), (3, 3))
        deconv = Conv_Block(deconv, self.model_width * (2 ** 2), (3, 3))
        # Decoder Level 2
        skip_connection = convs["conv2"]
        if self.D_S == 1:
            # For Deep Supervision
            level = tf.keras.layers.Conv2D(1, (1, 1), name='level2')(deconv)
            levels.append(level)
        if self.is_transconv:
            deconv = trans_conv2D(deconv, self.model_width * (2 ** 1))
        elif not self.is_transconv:
            deconv = upConv_Block(deconv)
        if self.LSTM == 1:
            x1 = tf.keras.layers.Reshape(target_shape=(1, 112, 112, self.model_width * (2 ** 1)))(skip_connection)
            x2 = tf.keras.layers.Reshape(target_shape=(1, 112, 112, self.model_width * (2 ** 1)))(deconv)
            merge = tf.keras.layers.concatenate([x1, x2], axis=-1)
            deconv = tf.keras.layers.ConvLSTM2D(filters=self.model_width * (2 ** 0), kernel_size=(3, 3), padding='same', return_sequences=False, go_backwards=True, kernel_initializer='he_normal')(merge)
        deconv = Conv_Block(deconv, self.model_width * (2 ** 1), (3, 3))
        deconv = Conv_Block(deconv, self.model_width * (2 ** 1), (3, 3))
        # Decoder Level 1
        skip_connection = convs["conv1"]
        if self.D_S == 1:
            # For Deep Supervision
            level = tf.keras.layers.Conv2D(1, (1, 1), name='level1')(deconv)
            levels.append(level)
        if self.is_transconv:
            deconv = trans_conv2D(deconv, self.model_width * (2 ** 0))
        elif not self.is_transconv:
            deconv = upConv_Block(deconv)
        if self.LSTM == 1:
            x1 = tf.keras.layers.Reshape(target_shape=(1, 224, 224, self.model_width * (2 ** 0)))(skip_connection)
            x2 = tf.keras.layers.Reshape(target_shape=(1, 224, 224, self.model_width * (2 ** 0)))(deconv)
            merge = tf.keras.layers.concatenate([x1, x2], axis=-1)
            deconv = tf.keras.layers.ConvLSTM2D(filters=np.int32(self.model_width * (2 ** -1)), kernel_size=(3, 3), padding='same', return_sequences=False, go_backwards=True, kernel_initializer='he_normal')(merge)
        deconv = Conv_Block(deconv, self.model_width * (2 ** 0), (3, 3))
        deconv = Conv_Block(deconv, self.model_width * (2 ** 0), (3, 3))

        # Output
        outputs = []

        if self.problem_type == 'Classification':
            outputs = tf.keras.layers.Conv2D(self.output_nums, (1, 1), activation='softmax', name="out")(deconv)
        elif self.problem_type == 'Regression':
            outputs = tf.keras.layers.Conv2D(self.output_nums, (1, 1), activation='linear', name="out")(deconv)

        model = tf.keras.Model(inputs=[inputs], outputs=[outputs])

        if self.D_S == 1:
            levels.append(outputs)
            levels.reverse()
            model = tf.keras.Model(inputs=[inputs], outputs=levels)

        return model


if __name__ == '__main__':
    # Configurations
    length = 224  # Length of each Segment
    width = 224  # Length of each Segment
    model_name = 'DenseNet201_BCDUNet'  # UNet or UNetPP
    model_width = 32  # Width of the Initial Layer, subsequent layers start from here
    D_S = 1  # Turn on Deep Supervision
    A_E = 0  # Turn on AutoEncoder Mode for Feature Extraction
    LSTM = 1  # Turn on for LSTM
    num_dense_loop = 3  # Number of Dense Blocks in the BottleNeck Layer
    problem_type = 'Regression'
    output_nums = 1  # Number of Class for Classification Problems, always '1' for Regression Problems
    is_transconv = True  # True: Transposed Convolution, False: UpSampling
    '''Only required if the AutoEncoder Mode is turned on'''
    feature_number = 1024  # Number of Features to be Extracted
    #
    Model = BCDUNet_with_Pretrained_Encoder(length, width, model_width, problem_type=problem_type, output_nums=output_nums, ds=D_S, ae=A_E, lstm=LSTM, dense_loop=num_dense_loop, is_transconv=is_transconv).DenseNet201_BCDUNet()
    Model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0003), loss=tf.keras.losses.MeanAbsoluteError(), metrics=tf.keras.metrics.MeanSquaredError())
    Model.summary()