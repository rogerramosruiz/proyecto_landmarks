import torch.nn as nn

class Cnn(nn.Module):
    def __init__(self, num_classes):
        super(Cnn, self).__init__()
        

        self.convs = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        self.red_nn = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 14 * 14, 512), 
            nn.ReLU(),
            nn.Dropout(0.4), 
            nn.Linear(512, num_classes) 
        )
    def forward(self, x):
        x = self.convs(x)
        x = self.red_nn(x)
        return x