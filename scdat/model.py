import numpy as np
import torch
import torch.nn as nn

__all__ = ["LabelPredictor",  "SharedFeatureReconstructor",
           "SharedFeatureExtractor", "AdversarialNetwork"]


class FeatureEmbed(nn.Module):
    def __init__(self, num_genes, embed_dim=256, num_token=256, norm_layer=None):
        super().__init__()
        self.num_genes = num_genes
        self.num_token = num_token
        self.embed_dim = embed_dim
        self.d1 = nn.Linear(num_genes, embed_dim * num_token)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x):
        x = self.d1(x)
        x = torch.reshape(x, (x.shape[0], self.num_token, self.embed_dim))
        x = self.norm(x)
        return x


class LabelPredictor(nn.Module):
    def __init__(self, in_features, out_features):
        super(LabelPredictor, self).__init__()
        self.fc = nn.Linear(in_features, out_features)

    def forward(self, x):
        y = self.fc(x)
        return y

    def get_parameters(self):
        parameter_list = [{"params": self.parameters(), "lr_mult": 1, 'decay_mult': 2}]
        return parameter_list


class GradientReverseLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, coeff, input):
        ctx.coeff = coeff
        return input

    @staticmethod
    def backward(ctx, grad_outputs):
        coeff = ctx.coeff
        return None, -coeff * grad_outputs


class GradientReverseModule(nn.Module):
    def __init__(self, scheduler):
        super(GradientReverseModule, self).__init__()
        self.scheduler = scheduler
        self.global_step = 0.0
        self.coeff = 0.0
        self.grl = GradientReverseLayer.apply

    def forward(self, x):
        self.coeff = self.scheduler(self.global_step)
        self.global_step += 1.0
        return self.grl(self.coeff, x)


class SharedFeatureExtractor(nn.Module):
    def __init__(self, in_features, out_features, nhead, num_layers, num_token, dim_feedforward=256,
                 dropout=0.1, norm_layer=None):
        super(SharedFeatureExtractor, self).__init__()
        self.out_features = out_features
        self.cls_token = nn.Parameter(torch.randn(1, out_features), requires_grad=True)
        self.feature_embed = FeatureEmbed(in_features,
                                          embed_dim=out_features,
                                          num_token=num_token,
                                          norm_layer=norm_layer)
        encoder_layer = nn.TransformerEncoderLayer(d_model=out_features,
                                                   nhead=nhead,
                                                   batch_first=True,
                                                   dim_feedforward=dim_feedforward,
                                                   dropout=dropout)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def output_num(self):
        return self.out_features

    def forward(self, x):
        batch_size = x.shape[0]
        # [batch_size,genes]->[batch_size,num_token,embed_dim]
        x = self.feature_embed(x)
        # [1,embed_dim]->[batch_size,embed_dim]
        cls_tokens = self.cls_token.repeat(batch_size, 1).view(batch_size, 1, self.out_features)
        # 特征x加入cls,[batch_size,features]->[batch_size,1+features]
        cls_with_features = torch.cat((cls_tokens, x), dim=1)
        trans_feature = self.transformer_encoder(cls_with_features)
        embeded = trans_feature[:, 0]
        return embeded

    def get_parameters(self):
        parameter_list = [{"params": self.parameters(), "lr_mult": 1, 'decay_mult': 2}]
        return parameter_list


class SharedFeatureReconstructor(nn.Module):
    def __init__(self, in_features, out_feature, hidden_size=256):
        super(SharedFeatureReconstructor, self).__init__()
        self.in_features = in_features
        self.out_feature = out_feature
        self.hidden_size = hidden_size
        self.feature_layers = nn.Sequential(
            nn.Linear(in_features, self.hidden_size),
            nn.LeakyReLU(),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.LeakyReLU(),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.LeakyReLU(),
            nn.Linear(self.hidden_size, self.out_feature),
            nn.ReLU()
        )

    def output_num(self):
        return self.out_feature

    def forward(self, x, is_dec=False):
        enc = self.feature_layers(x)
        return enc

    def get_parameters(self):
        parameter_list = [{"params": self.parameters(), "lr_mult": 1, 'decay_mult': 2}]
        return parameter_list


def init_weights(m):
    classname = m.__class__.__name__
    if classname.find('Conv2d') != -1 or classname.find('ConvTranspose2d') != -1:
        nn.init.kaiming_uniform_(m.weight)
        nn.init.zeros_(m.bias)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)
    elif classname.find('Linear') != -1:
        nn.init.xavier_normal_(m.weight)
        nn.init.zeros_(m.bias)


class AdversarialNetwork(nn.Module):
    def __init__(self, in_feature, hidden_size):
        super(AdversarialNetwork, self).__init__()
        self.ad_layer1 = nn.Linear(in_feature, hidden_size)
        self.ad_layer2 = nn.Linear(hidden_size, hidden_size)
        self.ad_layer3 = nn.Linear(hidden_size, 1)
        self.relu1 = nn.ReLU()
        self.relu2 = nn.ReLU()
        self.dropout1 = nn.Dropout(0.5)
        self.dropout2 = nn.Dropout(0.5)
        self.sigmoid = nn.Sigmoid()
        self.apply(init_weights)
        self.iter_num = 0
        self.alpha = 10
        self.low = 0.0
        self.high = 1.0
        self.max_iter = 10000.0
        self.grl = GradientReverseModule(
            lambda step: self.aToBSheduler(step, 0.0, 1.0, gamma=10, max_iter=self.max_iter))

    def forward(self, x, reverse=True):
        if reverse:
            x = self.grl(x)
        x = self.ad_layer1(x)
        x = self.relu1(x)
        x = self.dropout1(x)
        x = self.ad_layer2(x)
        x = self.relu2(x)
        x = self.dropout2(x)
        y = self.ad_layer3(x)
        y = self.sigmoid(y)
        return y

    def output_num(self):
        return 1

    def get_parameters(self):
        return [{"params": self.parameters(), "lr_mult": 10, 'decay_mult': 2}]

    def aToBSheduler(self, step, A, B, gamma=10, max_iter=10000):
        ans = A + (2.0 / (1 + np.exp(- gamma * step * 1.0 / max_iter)) - 1.0) * (B - A)
        return float(ans)
