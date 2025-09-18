import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms, utils
import os
import numpy as np
import random
import string
from PIL import Image, ImageDraw, ImageFont
import io

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def weights_init(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        nn.init.normal_(m.weight.data, 0.0, 0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias.data, 0)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)

class TextEncoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, text_len):
        super(TextEncoder, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.fc = nn.Linear(embed_dim * text_len, 128)
        self.apply(weights_init)
    
    def forward(self, text):
        embedded = self.embedding(text)
        embedded = embedded.view(embedded.size(0), -1)
        return self.fc(embedded)

class Generator(nn.Module):
    def __init__(self, text_embed_dim=128):
        super(Generator, self).__init__()
        self.text_fc = nn.Linear(text_embed_dim, 28 * 28)
        self.main = nn.Sequential(
            nn.Conv2d(2, 64, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128, momentum=0.9),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64, momentum=0.9),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 1, 4, 2, 1),
            nn.Tanh()
        )
        self.apply(weights_init)

    def forward(self, cover, text_embed):
        text_img = self.text_fc(text_embed).view(-1, 1, 28, 28)
        x = torch.cat([cover, text_img], dim=1)
        return self.main(x)

class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        self.conv1 = nn.Conv2d(1, 64, 4, 2, 1)
        self.conv2 = nn.Conv2d(64, 128, 4, 2, 1)
        self.conv3 = nn.Conv2d(128, 256, 4, 2, 1)
        self.fc = nn.Linear(256 * 3 * 3, 1)
        self.apply(weights_init)

    def forward(self, x):
        x = F.leaky_relu(self.conv1(x), 0.2)
        x = F.leaky_relu(self.conv2(x), 0.2)
        x = F.leaky_relu(self.conv3(x), 0.2)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return torch.sigmoid(x)

class Decoder(nn.Module):
    def __init__(self, vocab_size, text_len):
        super(Decoder, self).__init__()
        self.main = nn.Sequential(
            nn.Conv2d(1, 64, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128, momentum=0.9),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64, momentum=0.9),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.ReLU(inplace=True)
        )
        self.fc = nn.Linear(32 * 28 * 28, vocab_size * text_len)
        self.apply(weights_init)

    def forward(self, stego):
        x = self.main(stego)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x.view(-1, text_len, vocab_size)

class TextImageDataset(Dataset):
    def __init__(self, image_dataset, text_len, vocab):
        self.images = image_dataset
        self.text_len = text_len
        self.vocab = vocab
        self.char_to_idx = {c: i for i, c in enumerate(vocab)}

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image, _ = self.images[idx]
        text = ''.join(random.choices(self.vocab, k=self.text_len))
        text_indices = [self.char_to_idx[c] for c in text]
        return image, torch.tensor(text_indices, dtype=torch.long), text

def calculate_psnr(img1, img2):
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    max_pixel = 1.0
    psnr = 20 * torch.log10(max_pixel / torch.sqrt(mse))
    return psnr.item()

def save_image_with_text(cover, stego, texts, pred_texts, epoch, vocab):
    cover = (cover[:8].cpu() + 1) / 2
    stego = (stego[:8].cpu() + 1) / 2
    cover = cover.numpy().transpose(0, 2, 3, 1) * 255
    stego = stego.numpy().transpose(0, 2, 3, 1) * 255
    cover = cover.astype(np.uint8).reshape(8, 28, 28)
    stego = stego.astype(np.uint8).reshape(8, 28, 28)
    
    cover_output = np.zeros((28 + 20, 8 * 28), dtype=np.uint8)
    stego_output = np.zeros((28 + 20, 8 * 28), dtype=np.uint8)
    
    for i in range(8):
        cover_output[0:28, i*28:(i+1)*28] = cover[i]
        stego_output[0:28, i*28:(i+1)*28] = stego[i]
    
    cover_pil = Image.fromarray(cover_output, mode='L')
    stego_pil = Image.fromarray(stego_output, mode='L')
    draw_cover = ImageDraw.Draw(cover_pil)
    draw_stego = ImageDraw.Draw(stego_pil)
    try:
        font = ImageFont.truetype("arial.ttf", 10)
    except:
        font = ImageFont.load_default()
    
    for i in range(8):
        true_text = texts[i][:10]
        pred_text = ''.join([vocab[p] for p in pred_texts[i][:10]])
        draw_cover.text((i*28, 28), f"T: {true_text}", fill=255, font=font)
        draw_stego.text((i*28, 28), f"P: {pred_text}", fill=255, font=font)
    
    cover_pil.save(f'/kaggle/working/folder_name/original_epoch_{epoch+1}.png')
    stego_pil.save(f'/kaggle/working/folder_name/stego_epoch_{epoch+1}.png')

os.makedirs('/kaggle/working/folder_name', exist_ok=True)

vocab = string.ascii_letters + string.digits + string.punctuation + ' '
vocab_size = len(vocab)
text_len = 10
embed_dim = 64

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

images = datasets.FashionMNIST(root='./data', train=True, download=True, transform=transform)
dataset = TextImageDataset(images, text_len, vocab)
dataloader = DataLoader(dataset, batch_size=64, shuffle=True)

text_encoder = TextEncoder(vocab_size, embed_dim, text_len).to(device)
G = Generator().to(device)
D = Discriminator().to(device)
Dec = Decoder(vocab_size, text_len).to(device)

optimizer_TE = optim.Adam(text_encoder.parameters(), lr=0.0002, betas=(0.5, 0.999))
optimizer_G = optim.Adam(G.parameters(), lr=0.0002, betas=(0.5, 0.999))
optimizer_D = optim.Adam(D.parameters(), lr=0.0002, betas=(0.5, 0.999))
optimizer_Dec = optim.Adam(Dec.parameters(), lr=0.0002, betas=(0.5, 0.999))

scheduler_TE = optim.lr_scheduler.StepLR(optimizer_TE, step_size=10, gamma=0.5)
scheduler_G = optim.lr_scheduler.StepLR(optimizer_G, step_size=10, gamma=0.5)
scheduler_D = optim.lr_scheduler.StepLR(optimizer_D, step_size=10, gamma=0.5)
scheduler_Dec = optim.lr_scheduler.StepLR(optimizer_Dec, step_size=10, gamma=0.5)

criterion_adv = nn.BCELoss()
criterion_recon = nn.CrossEntropyLoss()
criterion_mse = nn.MSELoss()
recon_weight = 10.0

num_epochs = 50
for epoch in range(num_epochs):
    total_mse_cover = 0.0
    total_psnr_cover = 0.0
    total_text_acc = 0.0
    batch_count = 0

    for i, (cover, text_indices, texts) in enumerate(dataloader):
        batch_size = cover.size(0)
        cover = cover.to(device)
        text_indices = text_indices.to(device)

        real_label = torch.full((batch_size, 1), 1.0, dtype=torch.float, device=device)
        fake_label = torch.full((batch_size, 1), 0.0, dtype=torch.float, device=device)

        text_embed = text_encoder(text_indices)
        stego = G(cover, text_embed)

        d_real = D(cover)
        loss_d_real = criterion_adv(d_real, real_label)

        d_fake = D(stego.detach())
        loss_d_fake = criterion_adv(d_fake, fake_label)

        loss_d = (loss_d_real + loss_d_fake) / 2

        optimizer_D.zero_grad()
        loss_d.backward()
        optimizer_D.step()

        decoded = Dec(stego.detach())
        loss_dec = criterion_recon(decoded.view(-1, vocab_size), text_indices.view(-1))

        optimizer_Dec.zero_grad()
        loss_dec.backward()
        optimizer_Dec.step()

        d_fake = D(stego)
        loss_g_adv = criterion_adv(d_fake, real_label)

        decoded = Dec(stego)
        loss_recon = criterion_recon(decoded.view(-1, vocab_size), text_indices.view(-1))

        loss_g = loss_g_adv + recon_weight * loss_recon

        optimizer_G.zero_grad()
        optimizer_TE.zero_grad()
        loss_g.backward()
        optimizer_G.step()
        optimizer_TE.step()

        mse_cover = criterion_mse(stego, cover).item()
        psnr_cover = calculate_psnr(stego, cover)
        pred_text = decoded.argmax(dim=-1)
        text_acc = (pred_text == text_indices).float().mean().item()

        total_mse_cover += mse_cover
        total_psnr_cover += psnr_cover
        total_text_acc += text_acc
        batch_count += 1

        if i % 100 == 0:
            print(f'Epoch [{epoch}/{num_epochs}] Batch [{i}/{len(dataloader)}] '
                  f'Loss_D: {loss_d.item():.4f} Loss_G: {loss_g.item():.4f} Loss_Dec: {loss_dec.item():.4f}')

        if i == 0:
            with torch.no_grad():
                save_image_with_text(cover, stego, texts, pred_text.cpu(), epoch, vocab)

    if (epoch + 1) % 2 == 0:
        avg_mse_cover = total_mse_cover / batch_count
        avg_psnr_cover = total_psnr_cover / batch_count
        avg_text_acc = total_text_acc / batch_count
        print(f'Epoch [{epoch + 1}/{num_epochs}] Statistics: '
              f'Avg MSE Cover-Stego: {avg_mse_cover:.4f}, Avg PSNR Cover-Stego: {avg_psnr_cover:.2f} dB, '
              f'Avg Text Accuracy: {avg_text_acc:.4f}')

    scheduler_TE.step()
    scheduler_G.step()
    scheduler_D.step()
    scheduler_Dec.step()

# torch.save(text_encoder.state_dict(), '/kaggle/working/folder_name/text_encoder.pth')
# torch.save(G.state_dict(), '/kaggle/working/folder_name/generator.pth')
# torch.save(D.state_dict(), '/kaggle/working/folder_name/discriminator.pth')
# torch.save(Dec.state_dict(), '/kaggle/working/folder_name/decoder.pth')