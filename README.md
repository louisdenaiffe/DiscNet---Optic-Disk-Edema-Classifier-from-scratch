# DiscNet : Optic-Disk-Edema-Classifier-from-scratch

- The model can be found and downloaded on Kaggle [here](https://www.kaggle.com/models/louisdenaiffe/discnet-optic-disc-edema-classifier)
- DiscNet is a small convolutional neural network (~98k parameters) trained from scratch to classify color fundus photographs of the optic disc into three classes: Normal, Papilledema (optic disc edema) and Pseudopapilledema.
- It was built as an educational project in neuro-ophthalmology and deep learning. It is not validated for clinical use, and must not be used for diagnosis.

<table>
  <tr>
    <th align="center">Normal</th>
    <th align="center">Pseudopapilledema</th>
    <th align="center">Papilledema</th>
  </tr>
  <tr>
    <td><img width="240" height="240" alt="685" src="https://github.com/user-attachments/assets/795ffca0-c555-436c-b733-ee4a2cfe628e" /></td>
    <td><img width="240" height="240" alt="155" src="https://github.com/user-attachments/assets/3c73a765-0a59-421c-9afa-15a8f1162ffe" /></td>
    <td><img width="240" height="240" alt="215" src="https://github.com/user-attachments/assets/06f90d78-79ae-4028-a13f-e4566099899e" /></td>
  </tr>
</table>

- On a held-out test set of 206 images it reaches 93.7% accuracy (macro F1 0.929), with 100% recall on the Papilledema class (45/45 swollen discs detected).


## How to use it:

 - Input: RGB fundus image, resized to 240×240, pixel values scaled to [0, 1] (no mean/std normalization). Tensor shape [N, 3, 240, 240]. Output: raw logits, shape [N, 3], in the order ["Normal", "Papilledema", "Pseudopapilledema"]. Apply softmax for probabilities, argmax for the predicted class.

```python
import torch
from PIL import Image
from model import DiscNet, CLASS_NAMES, TRANSFORM

model = DiscNet()
model.load_state_dict(torch.load("best_noaug.pt", map_location="cpu"))
model.eval()

x = TRANSFORM(Image.open("fundus.jpg").convert("RGB")).unsqueeze(0)
with torch.no_grad():
    probs = torch.softmax(model(x), dim=1)[0]
print(CLASS_NAMES[probs.argmax()], probs.tolist())
```
 - Known, preventable failures:
    - Forgetting `model.eval()` gives unstable predictions (dropout and batch statistics stay active).
    - Applying ImageNet mean/std normalization, which the model was not trained with, will degrade results.
    - Images very different from the training data (other cameras, non-disc-centered photos, OCT, smartphone fundus photos) are out of distribution.


## Training data

 - The Identification of Pseudo papilledema dataset on Kaggle, originally published by Kim, U. (2018), Machine learning for Pseudopapilledema, [OSF](https://doi.org/10.17605/OSF.IO/2W5CE), and associated with Ahn et al. (2019), BMC Ophthalmology 19:178.

1,369 fundus images: 779 Normal, 295 Papilledema, 295 Pseudopapilledema.

 - Note: according to Ahn et al. (2019), the "Papilledema" class mostly contains other optic neuropathies with a swollen disc (mainly ischemic optic neuropathy and optic neuritis), with only a small number of true papilledema cases. The class is best understood as optic disc edema in general.

 - Pre-processing: images resized to 240×240 (most were already that size) and converted to tensors scaled to [0, 1]. No data augmentation was used in the final model (an augmented variant was tested and performed worse).
