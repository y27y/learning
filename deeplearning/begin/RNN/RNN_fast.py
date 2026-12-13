import torch
from torch import nn
from d2l import torch as d2l

import deeplearning.begiin.RNN.RNN as RNN

batch_size, num_steps = 32, 35
train_iter, vocab = RNN.load_data_time_machine(batch_size, num_steps)

num_hiddens = 256
embed_size = 128
# 使用词嵌入时，RNN 的输入维度是 embed_size 而不是词表大小
rnn_layer = nn.RNN(embed_size, num_hiddens)

class RNNModel(nn.Module):
    def __init__(self, rnn_layer, vocab_size, embed_size=128, **kwargs):
        super(RNNModel, self).__init__(**kwargs)

        self.rnn = rnn_layer
        self.vocab_size = vocab_size
        self.embed_size = embed_size
        self.num_hiddens = self.rnn.hidden_size
        self.embedding = nn.Embedding(vocab_size, embed_size)

        # 如果RNN是双向的（之后将介绍），num_directions应该是2，否则应该是1
        if not self.rnn.bidirectional:
            self.num_directions = 1
            self.linear = nn.Linear(self.num_hiddens, self.vocab_size)
        else:
            self.num_directions = 2
            self.linear = nn.Linear(self.num_hiddens * 2, self.vocab_size)

    def forward(self, inputs, state):
        X = self.embedding(inputs.T.long())
        Y, state = self.rnn(X, state)
        # 把每个时间步的隐藏状态映射回词表大小，得到预测分布
        output = self.linear(Y.reshape(-1, Y.shape[-1]))
        return output, state

    def begin_state(self, device, batch_size=1):
        shape = (self.num_directions * self.rnn.num_layers,
                 batch_size, self.num_hiddens)
        if isinstance(self.rnn, nn.LSTM):
            return (torch.zeros(shape, device=device),
                    torch.zeros(shape, device=device))
        return torch.zeros(shape, device=device)


if __name__ == '__main__':
    device = d2l.try_gpu()
    net = RNNModel(rnn_layer, vocab_size=len(vocab), embed_size=embed_size)
    net = net.to(device)  
    num_epochs, lr = 500, 1
    RNN.train_ch8(net, train_iter, vocab, lr, num_epochs, device)
    print(RNN.predict_ch8('time traveller', 30, net, vocab, device))