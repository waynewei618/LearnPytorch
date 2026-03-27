from torchvision.datasets import FashionMNIST
from torchvision import transforms
import torch.utils.data as Data
import numpy as np
import matplotlib.pyplot as plt
from args import get_args


args = get_args()

train_data = FashionMNIST(
    root='../data',
    train=True,
    transform=transforms.Compose(
        [transforms.Resize(size=args.photo_size), transforms.ToTensor()]
    ),
    download=True,
)

train_loader = Data.DataLoader(
    dataset=train_data, batch_size=args.batch_size, shuffle=True, num_workers=0
)

for step, (bx, by) in enumerate(train_loader):
    if step > 0:
        break

batch_x = bx.squeeze().numpy()
batch_y = by.numpy()
class_label = train_data.classes
print(class_label)

plt.figure(figsize=(12, 5))
for ii in np.arange(len(batch_y)):
    plt.subplot(4, 16, ii + 1)
    plt.imshow(batch_x[ii, :, :], cmap=plt.cm.gray)
    plt.title(class_label[batch_y[ii]], size=10)
    plt.axis('off')
    plt.subplots_adjust(wspace=0.05)
plt.show()
