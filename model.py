import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

EPSILON = 1e-6
class BAP(nn.Module):
    def forward(self, features, attentions):
        B, C, H, W = features.size()
        features = features / float(H * W)
        feature_matrix = torch.einsum('imjk,injk->imn', (attentions, features)).reshape(B, -1).float()
        feature_matrix_raw = torch.sign(feature_matrix) * torch.sqrt(torch.abs(feature_matrix) + EPSILON)
        feature_matrix = F.normalize(feature_matrix_raw, dim=-1)
        if self.training:
            fake_att = torch.zeros_like(attentions).uniform_(0, 2)
        else:
            fake_att = torch.ones_like(attentions)
        counterfactual_feature = torch.einsum('imjk,injk->imn', (fake_att, features)).reshape(B, -1).float()

        counterfactual_feature = torch.sign(counterfactual_feature) * torch.sqrt(torch.abs(counterfactual_feature) + EPSILON)

        counterfactual_feature = F.normalize(counterfactual_feature, dim=-1)
        return feature_matrix, counterfactual_feature


class AttentionNet(nn.Module):
    def __init__(self, num_classes, M=32, lambda_c=0.5, lambda_s=0.5, reflect_pad=False, pretrained=True):
        super().__init__()
        self.M = M
        self.num_features = c = 2048

        weights = models.ResNet101_Weights.IMAGENET1K_V1 if pretrained else None
        resnet = models.resnet101(weights=weights)

        resnet.layer4[0].conv2.stride = (1, 1)
        resnet.layer4[0].downsample[0].stride = (1, 1)
        self.features = nn.Sequential(*list(resnet.children())[:-2])
        if reflect_pad:
            for m in self.features.modules():
                if isinstance(m, nn.Conv2d) and m.padding != (0, 0):
                    m.padding_mode = "reflect"

        self.lambda_c, self.lambda_s = lambda_c, lambda_s
        self.phi, self.psi = nn.Linear(c, c), nn.Linear(c, c)
        self.alpha, self.beta = nn.Linear(c, c // 8), nn.Linear(c, c // 8)

        self.attentions = nn.Sequential(
            nn.Conv2d(c, M, kernel_size=1, bias=False), nn.BatchNorm2d(M, eps=0.001), nn.ReLU(inplace=True))

        self.bap = BAP()

        self.fc = nn.Linear(M * c, num_classes, bias=False)

    def refine(self, x):
        s = x.mean(1)
        channel = ((x / x.shape[2]) @ torch.sigmoid(self.phi(s)).unsqueeze(2)) * torch.sigmoid(self.psi(s)).unsqueeze(1)
        q = torch.tanh(self.alpha(x)) @ torch.tanh(self.beta(x)).transpose(1, 2)
        return x + self.lambda_c * channel + self.lambda_s * q @ (x / x.shape[1])

    def maps(self, x):
        feature_maps = self.features(x)
        f = feature_maps.flatten(2).transpose(1, 2)  # B x N x C
        attention_maps = self.attentions(self.refine(f).transpose(1, 2).reshape(feature_maps.shape))
        return feature_maps, attention_maps

    def visualize(self, x):
        feature_maps, attention_maps = self.maps(x)
        feature_matrix, _ = self.bap(feature_maps, attention_maps)
        return self.fc(feature_matrix * 100.), attention_maps

    def forward(self, x):
        feature_maps, attention_maps = self.maps(x)
        feature_matrix, feature_matrix_hat = self.bap(feature_maps, attention_maps)

        p = self.fc(feature_matrix * 100.)

        if self.training:
            attention_weights = torch.sqrt(attention_maps.sum(dim=(2, 3)).detach().float() + EPSILON)
            attention_weights = F.normalize(attention_weights, p=1, dim=1)
            k_index = torch.multinomial(attention_weights, 2, replacement=True)
            rows = torch.arange(x.size(0), device=x.device)[:, None]
            attention_map = attention_maps[rows, k_index]
        else:
            attention_map = torch.mean(attention_maps, dim=1, keepdim=True)

        return p, p - self.fc(feature_matrix_hat * 100.), feature_matrix, attention_map


def load_model(path, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(path, map_location=device)
    model = AttentionNet(len(ckpt["classes"]), reflect_pad=ckpt["reflect_pad"], pretrained=False)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt["classes"]
