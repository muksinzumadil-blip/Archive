from fastapi import FastAPI,HTTPException,File,UploadFile
import torch
import torch.nn as nn
import torchvision
import io
import uvicorn
from torchvision import datasets,transforms
from PIL import Image

euro_app = FastAPI(title="EuroSAT")

transforms = transforms.Compose([
    transforms.Resize((64,64)),
    transforms.ToTensor()])

classes = [([3, 64, 64])]

class EuroSAT(nn.Module):
  def __init__(self):
    super().__init__()

    self.first = nn.Sequential(
        nn.Conv2d(3,32,kernel_size=3,padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Conv2d(32,64,kernel_size=3,padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Conv2d(64,128,kernel_size=3,padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )

    self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(128*8*8,128),
        nn.ReLU(),
        nn.Dropout(0.5),

        nn.Linear(128,10),
    )

  def forward(self,x):
    x = self.first(x)
    x = self.second(x)
    return x


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = EuroSAT().to(device)
model.load_state_dict(torch.load("my_archive.pth", map_location=device))
model.eval()


@euro_app.post("/predict")
async def create(image: UploadFile = File(...)):
    image = Image.open(io.BytesIO(await image.read())).convert("RGB")
    tensor = transforms(image).unsqueeze(0)


    with torch.no_grad():
        output = model(tensor).argmax(1).item()
        result = classes[output]

        return { "Answer":result}


if __name__ == "__main__":
    uvicorn.run(euro_app, host="127.0.0.1", port=8000)
