from flask import Flask, render_template, request
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

app = Flask(__name__)

# ---------- CLASSES ----------
CLASSES = [
    'Asian Green Bee-Eater',
    'Brown-Headed Barbet',
    'Cattle Egret',
    'Common Kingfisher',
    'Common Myna',
    'Common Tailorbird',
    'Coppersmith Barbet',
    'Forest Wagtail',
    'Hoopoe',
    'Indian Grey Hornbill',
    'Indian Roller',
    'Jungle Babbler',
    'Northern Lapwing',
    'Red-Wattled Lapwing',
    'White-Breasted Kingfisher'
]

# ---------- DEVICE ----------
device = torch.device("cpu")

# ---------- LOAD MODEL ----------
model = models.resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(CLASSES))

checkpoint = torch.load(
    "app/model/resnet50_birds15.pth",
    map_location=device
)

model.load_state_dict(checkpoint["model_state"])

model.to(device)
model.eval()

# ---------- IMAGE TRANSFORM ----------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ---------- BIRD INFO ----------
BIRD_INFO = {
    "Asian Green Bee-Eater": {
        "Scientific Name": "Merops orientalis",
        "Origin": "South and Southeast Asia",
        "Habitat": "Open grasslands, farmlands, forest edges",
        "Diet": "Flying insects such as bees, wasps, and dragonflies",
        "Life Expectancy": "6–10 years",
        "Size": "16–18 cm",
        "Behavior": "Aerial insect hunter, often seen perched in groups",
        "Distinctive Feature": "Bright green body with long central tail feathers",
        "Conservation Status": "Least Concern",
        "Interesting Fact": "Removes insect stingers by beating prey on hard surfaces"
    },

    "Brown-Headed Barbet": {
        "Scientific Name": "Psilopogon zeylanicus",
        "Origin": "Indian subcontinent",
        "Habitat": "Woodlands, plantations, urban gardens",
        "Diet": "Fruits, figs, berries, insects",
        "Life Expectancy": "10–12 years",
        "Size": "26–27 cm",
        "Behavior": "Mostly solitary and territorial",
        "Distinctive Feature": "Large bill and brown head",
        "Conservation Status": "Least Concern",
        "Interesting Fact": "Important seed disperser for fruiting trees"
    },

    "Cattle Egret": {
        "Scientific Name": "Bubulcus ibis",
        "Origin": "Africa, Asia, Europe",
        "Habitat": "Grasslands, wetlands, agricultural fields",
        "Diet": "Insects disturbed by grazing animals",
        "Life Expectancy": "15–20 years",
        "Size": "46–56 cm",
        "Behavior": "Often follows cattle and farm machinery",
        "Distinctive Feature": "White plumage with yellow bill",
        "Conservation Status": "Least Concern",
        "Interesting Fact": "Expanded worldwide due to agricultural practices"
    },

    "Common Kingfisher": {
        "Scientific Name": "Alcedo atthis",
        "Origin": "Europe, Asia, North Africa",
        "Habitat": "Rivers, lakes, streams",
        "Diet": "Small fish, aquatic insects",
        "Life Expectancy": "6–7 years",
        "Size": "16–17 cm",
        "Behavior": "Dives headfirst to catch prey",
        "Distinctive Feature": "Electric blue and orange plumage",
        "Conservation Status": "Least Concern",
        "Interesting Fact": "Can compensate for water refraction while hunting"
    },

    "Common Myna": {
        "Scientific Name": "Acridotheres tristis",
        "Origin": "South Asia",
        "Habitat": "Urban areas, farmland, forests",
        "Diet": "Omnivorous – insects, fruits, food scraps",
        "Life Expectancy": "12–15 years",
        "Size": "23 cm",
        "Behavior": "Highly social and intelligent",
        "Distinctive Feature": "Yellow eye patch and legs",
        "Conservation Status": "Least Concern",
        "Interesting Fact": "Known for mimicking human speech"
    },

    "Common Tailorbird": {
        "Scientific Name": "Orthotomus sutorius",
        "Origin": "South Asia",
        "Habitat": "Shrubs, gardens, forest edges",
        "Diet": "Insects and small invertebrates",
        "Life Expectancy": "8–10 years",
        "Size": "13–14 cm",
        "Behavior": "Active and vocal",
        "Distinctive Feature": "Stitches leaves together to build nests",
        "Conservation Status": "Least Concern",
        "Interesting Fact": "Inspired the character ‘Darzee’ in The Jungle Book"
    },

    "Coppersmith Barbet": {
        "Scientific Name": "Psilopogon haemacephalus",
        "Origin": "South and Southeast Asia",
        "Habitat": "Urban areas, forests, orchards",
        "Diet": "Fruits, figs, insects",
        "Life Expectancy": "12–15 years",
        "Size": "15–17 cm",
        "Behavior": "Solitary and territorial",
        "Distinctive Feature": "Red forehead and throat",
        "Conservation Status": "Least Concern",
        "Interesting Fact": "Named after its repetitive ‘tuk-tuk’ call"
    },

    "Forest Wagtail": {
        "Scientific Name": "Dendronanthus indicus",
        "Origin": "East and Southeast Asia",
        "Habitat": "Dense forests and woodland floors",
        "Diet": "Insects and larvae",
        "Life Expectancy": "8–10 years",
        "Size": "18 cm",
        "Behavior": "Constant tail wagging",
        "Distinctive Feature": "Camouflaged brown and white body",
        "Conservation Status": "Least Concern",
        "Interesting Fact": "Migratory species visiting India in winter"
    },

    "Hoopoe": {
        "Scientific Name": "Upupa epops",
        "Origin": "Africa, Europe, Asia",
        "Habitat": "Open fields, grasslands",
        "Diet": "Insects, worms, larvae",
        "Life Expectancy": "10 years",
        "Size": "25–29 cm",
        "Behavior": "Ground forager",
        "Distinctive Feature": "Fan-shaped crest",
        "Conservation Status": "Least Concern",
        "Interesting Fact": "National bird of Israel"
    },

    "Indian Grey Hornbill": {
        "Scientific Name": "Ocyceros birostris",
        "Origin": "Indian subcontinent",
        "Habitat": "Dry forests and urban areas",
        "Diet": "Fruits, insects, small reptiles",
        "Life Expectancy": "20–25 years",
        "Size": "45–50 cm",
        "Behavior": "Monogamous pairs",
        "Distinctive Feature": "Large curved beak",
        "Conservation Status": "Least Concern",
        "Interesting Fact": "Female seals herself inside nest cavity during breeding"
    },

    "Indian Roller": {
        "Scientific Name": "Coracias benghalensis",
        "Origin": "South Asia",
        "Habitat": "Open grasslands, farmlands",
        "Diet": "Insects, small reptiles",
        "Life Expectancy": "10–12 years",
        "Size": "30–34 cm",
        "Behavior": "Performs aerial rolls during breeding season",
        "Distinctive Feature": "Bright blue wings",
        "Conservation Status": "Least Concern",
        "Interesting Fact": "State bird of several Indian states"
    },

    "Jungle Babbler": {
        "Scientific Name": "Argya striata",
        "Origin": "Indian subcontinent",
        "Habitat": "Forests, gardens, villages",
        "Diet": "Insects, fruits, grains",
        "Life Expectancy": "12–15 years",
        "Size": "25 cm",
        "Behavior": "Highly social, moves in groups",
        "Distinctive Feature": "Grey-brown plumage",
        "Conservation Status": "Least Concern",
        "Interesting Fact": "Nicknamed the ‘Seven Sisters’ bird"
    },

    "Northern Lapwing": {
        "Scientific Name": "Vanellus vanellus",
        "Origin": "Europe and Asia",
        "Habitat": "Wetlands, grasslands",
        "Diet": "Insects and worms",
        "Life Expectancy": "10–15 years",
        "Size": "28–31 cm",
        "Behavior": "Aggressive nest defender",
        "Distinctive Feature": "Long crest",
        "Conservation Status": "Near Threatened",
        "Interesting Fact": "Migratory winter visitor to India"
    },

    "Red-Wattled Lapwing": {
        "Scientific Name": "Vanellus indicus",
        "Origin": "South Asia",
        "Habitat": "Wetlands, open grounds",
        "Diet": "Insects, worms",
        "Life Expectancy": "15 years",
        "Size": "33–35 cm",
        "Behavior": "Noisy and alert",
        "Distinctive Feature": "Red facial wattles",
        "Conservation Status": "Least Concern",
        "Interesting Fact": "Famous for its loud alarm calls"
    },

    "White-Breasted Kingfisher": {
        "Scientific Name": "Halcyon smyrnensis",
        "Origin": "South and Southeast Asia",
        "Habitat": "Near water bodies, farmlands",
        "Diet": "Fish, frogs, insects",
        "Life Expectancy": "10–14 years",
        "Size": "28 cm",
        "Behavior": "Perch-and-wait predator",
        "Distinctive Feature": "Chestnut body with white breast",
        "Conservation Status": "Least Concern",
        "Interesting Fact": "Unlike most kingfishers, hunts away from water too"
    }
}

# ---------- ROUTES ----------
@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    info = None

    if request.method == "POST":
        image = request.files["image"]

        img = Image.open(image).convert("RGB")
        img = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(img)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(probs, 1)

            prediction = CLASSES[predicted.item()]
            info = BIRD_INFO[prediction]

    return render_template("index.html", prediction=prediction, info=info)

if __name__ == "__main__":
    app.run(debug=True)
