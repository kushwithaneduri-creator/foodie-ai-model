from flask import Flask, request, jsonify
from flask_cors import CORS
import random
import re
import pickle
import os
import csv
import difflib
from itertools import zip_longest
from datetime import datetime
import threading
import warnings
warnings.filterwarnings('ignore')

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
CORS(app)

# ====================================================
# FOODBOT MODEL
# ====================================================
class FoodBot:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 3),
            max_features=5000,
            min_df=1,
            max_df=0.9,
            sublinear_tf=True
        )

        self.classifier = LogisticRegression(
            C=2.0,
            max_iter=2000,
            random_state=42,
            class_weight='balanced'
        )
        self.label_encoder = LabelEncoder()

        self.is_trained = False
        self.training_accuracy = 0.0
        self.vocabulary = None

        # Full corpus vectors, kept for nearest-neighbor fallback
        self.X_train_vectors = None
        self.vocab_words = set()

        # Context memory
        self.context = {
            'last_food': None,
            'multi_pending': [],
            'cart': [],
            'order_history': [],
            'awaiting_confirmation': False,
            'awaiting_order_review': False,
            'awaiting_reorder_choice': False,
            'awaiting_delivery_address': False,
            'delivery_address': None,
            'reorder_candidate': [],
            'just_confirmed': False,
            'last_order_time': None,
            'session_active': True
        }

        # Build training data
        self.training_data = self._build_training_data()

    def _build_training_data(self):
        """Expanded training data with better coverage"""
        data = []

        # ===== GREETINGS =====
        greetings = [
            "hi", "hello", "hey", "hii", "heyy", "hiya", "good morning",
            "good evening", "good afternoon", "howdy", "hola", "namaste",
            "yo", "sup", "what's up", "how are you", "hey there",
            "hello there", "good day", "greetings"
        ]
        for g in greetings:
            data.append((g, "greeting"))

        # ===== MENU =====
        menus = [
            "show menu", "menu", "what do you have", "what can i eat",
            "food menu", "list items", "show items", "available items",
            "what is on the menu", "menu items", "full menu", "show all food",
            "list menu", "display menu", "what are your options",
            "what food do you serve", "tell me about menu", "i want to see menu",
            "menu please", "show menu please", "what's on the menu"
        ]
        for m in menus:
            data.append((m, "menu"))

        # ===== PRICES =====
        prices = [
            "price", "prices", "how much", "cost", "price of pizza",
            "biryani price", "burger cost", "dosa price", "what's the price",
            "how much does it cost", "price list", "menu prices", "food prices",
            "pricing", "is it expensive", "what are the rates"
        ]
        for p in prices:
            data.append((p, "price"))

        # ===== TRACKING =====
        tracking = [
            "track order", "where is my order", "order status",
            "track my order", "status of my order", "where is my food",
            "order tracking", "check order", "tracking", "status",
            "where's my order", "is my order ready", "check my order",
            "delivery status", "my order status"
        ]
        for t in tracking:
            data.append((t, "tracking"))

        # ===== DELIVERY TIME =====
        delivery = [
            "delivery time", "how long", "when will it arrive",
            "delivery", "how much time", "when will i get",
            "arrival time", "estimated time", "how many minutes",
            "time taken", "delivery duration", "wait time",
            "how long to deliver", "delivery eta"
        ]
        for d in delivery:
            data.append((d, "delivery_time"))

        # ===== THANKS =====
        thanks = [
            "thanks", "thank you", "thankyou", "thx",
            "appreciate it", "thankful", "thanks a lot",
            "thank you so much", "much appreciated", "grateful",
            "thanks for your help", "thank you for the help"
        ]
        for t in thanks:
            data.append((t, "thanks"))

        # ===== LOCATION =====
        locations = [
            "where are you", "location", "address", "where is the restaurant",
            "your location", "directions", "where to find you",
            "what is the address", "location of restaurant", "store location",
            "where is your store", "how to reach", "near me", "find you",
            "where do you deliver", "delivery area", "service area"
        ]
        for l in locations:
            data.append((l, "location"))

        # ===== GOODBYE =====
        goodbyes = [
            "bye", "goodbye", "see you", "take care", "later",
            "bye bye", "exit", "quit", "good night", "see you later",
            "see you soon", "catch you later", "farewell"
        ]
        for g in goodbyes:
            data.append((g, "goodbye"))

        # ===== CANCEL =====
        cancels = [
            "cancel order", "cancel my order", "i want to cancel my order",
            "cancel the order", "remove my order", "delete order",
            "cancel delivery", "i want to cancel", "stop my order",
            "don't deliver", "call off order", "abort order"
        ]
        for c in cancels:
            data.append((c, "cancel"))

        # ===== COMPLAINTS =====
        complaints = [
            "complaint", "bad food", "not good", "disappointed",
            "worst food", "quality issue", "bad service",
            "late delivery", "wrong order", "issue with order",
            "problem", "not satisfied", "terrible", "horrible",
            "i have a complaint", "i want to complain"
        ]
        for c in complaints:
            data.append((c, "complaint"))

        # ===== RECOMMENDATIONS =====
        recommendations = [
            "recommend", "suggest", "what should i eat",
            "what's good", "best dish", "favorite",
            "popular items", "most ordered", "top dish",
            "chef special", "what do you suggest",
            "any recommendations", "what's popular",
            "best seller", "what is best", "what do you recommend"
        ]
        for r in recommendations:
            data.append((r, "recommendation"))

        # ===== FOOD ITEMS =====
        foods = {
            "pizza": ["pizza", "i want pizza", "give me pizza", "would like pizza", "can i have pizza"],
            "biryani": ["biryani", "i want biryani", "give me biryani", "chicken biryani"],
            "burger": ["burger", "i want burger", "give me burger", "cheeseburger", "would like a burger"],
            "dosa": ["dosa", "i want dosa", "give me dosa", "masala dosa", "order dosa"],
            "idli": ["idli", "i want idli", "give me idli", "sambar idli"],
            "ice cream": ["ice cream", "i want ice cream", "give me ice cream", "vanilla ice cream"],
            "pasta": ["pasta", "i want pasta", "give me pasta", "spaghetti"],
            "sandwich": ["sandwich", "i want sandwich", "give me sandwich", "club sandwich"],
            "tea": ["tea", "i want tea", "give me tea", "chai", "i want chai"],
            "coffee": ["coffee", "i want coffee", "give me coffee", "cappuccino", "latte"],
            "juice": ["juice", "i want juice", "give me juice", "fresh juice"],
            "cake": ["cake", "i want cake", "give me cake", "chocolate cake"],
            "pastry": ["pastry", "i want pastry", "give me pastry"],
            "gulab jamun": ["gulab jamun", "i want gulab jamun"],
            "jalebi": ["jalebi", "i want jalebi"],
            "rasgulla": ["rasgulla", "i want rasgulla"],
            "kheer": ["kheer", "i want kheer", "kheer please"],
            "fried rice": ["fried rice", "i want fried rice", "give me fried rice"],
            "noodles": ["noodles", "i want noodles", "give me noodles"],
            "spicy paneer": ["spicy paneer", "i want spicy paneer"],
            "chilli chicken": ["chilli chicken", "i want chilli chicken"],
            "mutton curry": ["mutton curry", "i want mutton curry"],
            "vindaloo": ["vindaloo", "i want vindaloo"],
            "cold drink": ["cold drink", "i want cold drink"],
            "milkshake": ["milkshake", "i want milkshake"],
            "lemonade": ["lemonade", "i want lemonade"],
            "smoothie": ["smoothie", "i want smoothie"],
            "mocktail": ["mocktail", "i want mocktail"]
        }

        for food, variations in foods.items():
            for v in variations:
                data.append((v, "food"))

        # ===== ORDER =====
        orders = [
            "i want to order", "i need food", "i am hungry", "i want food",
            "i want to eat", "can i order food", "get me food", "place an order",
            "i would like to order", "i want to order food", "let me order",
            "i need to eat", "i'm starving", "i'm craving food", "i feel hungry",
            "i want something to eat", "can i get food", "i want to buy food",
            "order something", "make an order", "i need a meal", "i want dinner",
            "i want lunch", "i want breakfast", "i'm craving", "i want to eat something",
            "feed me", "i want to place order", "let's order", "time to eat"
        ]
        for o in orders:
            data.append((o, "order"))

        # ===== CATEGORY REQUESTS =====
        categories = [
            ("sweet food", "sweet"), ("sweet items", "sweet"), ("something sweet", "sweet"),
            ("dessert", "sweet"), ("sweets", "sweet"),
            ("spicy food", "spicy"), ("spicy items", "spicy"), ("something spicy", "spicy"),
            ("hot food", "spicy"), ("masala food", "spicy"),
            ("drinks", "beverages"), ("beverages", "beverages"), ("something to drink", "beverages"),
            ("thirsty", "beverages"), ("cold drinks", "beverages"),
            ("main course", "main_course"), ("main dish", "main_course"), ("meal", "main_course")
        ]
        for c in categories:
            data.append(c)

        # ===== YES/CONFIRM =====
        confirms = [
            "yes", "yeah", "ok", "sure", "okay", "yep", "yup",
            "definitely", "absolutely", "go ahead", "please",
            "yes please", "confirm", "confirm order", "place order",
            "confirm", "i confirm", "order confirm", "yes confirm",
            "add to cart", "add it to cart", "add it", "add this",
            "put it in cart", "put in cart", "cart it", "buy it",
            "buy this", "checkout", "i'll take it", "ill take it",
            "book it", "order it", "get it", "proceed", "continue",
            "add to my cart", "yes add to cart", "sounds good",
            "that works", "lets do it", "let's do it", "i want this one"
        ]
        for c in confirms:
            data.append((c, "confirm"))

        # ===== NO/DENY =====
        denies = [
            "no", "nope", "not now", "later", "maybe later",
            "no thanks", "no thank you", "not interested",
            "no don't", "don't order", "nevermind", "forget it"
        ]
        for d in denies:
            data.append((d, "deny"))

        return data

    def train(self):
        print("Training FoodBot...")

        X_text = [item[0] for item in self.training_data]
        y_labels = [item[1] for item in self.training_data]

        y_encoded = self.label_encoder.fit_transform(y_labels)
        X_vectorized = self.vectorizer.fit_transform(X_text)
        self.vocabulary = self.vectorizer.vocabulary_

        # Keep the full training matrix around for nearest-neighbor lookups
        self.X_train_vectors = X_vectorized

        # Build a flat word set for typo correction
        for phrase, _ in self.training_data:
            self.vocab_words.update(phrase.split())

        self.classifier.fit(X_vectorized, y_encoded)

        y_pred = self.classifier.predict(X_vectorized)
        self.training_accuracy = accuracy_score(y_encoded, y_pred)
        self.is_trained = True

        print(f"Model trained! Accuracy: {self.training_accuracy:.2%}")
        return self.training_accuracy

    def correct_typos(self, text):
        """Snap unknown words to the closest known vocabulary word.
        Pure difflib (Python standard library) - no external service, no download."""
        words = text.split()
        corrected = []
        for w in words:
            if w in self.vocab_words or len(w) <= 2:
                corrected.append(w)
                continue
            matches = difflib.get_close_matches(w, self.vocab_words, n=1, cutoff=0.8)
            corrected.append(matches[0] if matches else w)
        return " ".join(corrected)

    def predict(self, text):
        if not self.is_trained:
            raise Exception("Model not trained!")

        text = text.lower().strip()
        text = re.sub(r'[^a-z0-9\s]', ' ', text); text = re.sub(r'\s+', ' ', text).strip()

        X_input = self.vectorizer.transform([text])

        y_pred = self.classifier.predict(X_input)[0]
        probs = self.classifier.predict_proba(X_input)[0]
        confidence = max(probs)

        intent = self.label_encoder.inverse_transform([y_pred])[0]
        return intent, confidence

    def nearest_neighbor_intent(self, text, threshold=0.30):
        """Fallback for when the classifier isn't confident: instead of trusting
        only the learned decision boundary, directly compare the input against
        every training phrase and borrow the intent of the closest one.
        This is what lets slightly different wording still get recognized."""
        text = text.lower().strip()
        text = re.sub(r'[^a-z0-9\s]', ' ', text); text = re.sub(r'\s+', ' ', text).strip()

        X_input = self.vectorizer.transform([text])
        sims = cosine_similarity(X_input, self.X_train_vectors)[0]
        best_idx = int(sims.argmax())
        best_score = float(sims[best_idx])

        if best_score >= threshold:
            intent = self.training_data[best_idx][1]
            return intent, best_score
        return None, best_score

    def save_model(self, filepath="foodbot_model.pkl"):
        if not self.is_trained:
            raise Exception("Cannot save untrained model!")

        model_data = {
            'vectorizer': self.vectorizer,
            'classifier': self.classifier,
            'label_encoder': self.label_encoder,
            'vocabulary': self.vocabulary,
            'is_trained': self.is_trained,
            'training_accuracy': self.training_accuracy,
            'X_train_vectors': self.X_train_vectors,
            'vocab_words': self.vocab_words,
            'training_data': self.training_data,
            'food_categories': food_categories,
            'responses': responses,
            'food_emojis': food_emojis
        }

        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)

        print(f"Model saved to {filepath}")
        return filepath

    def load_model(self, filepath="foodbot_model.pkl"):
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file {filepath} not found!")

        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)

        self.vectorizer = model_data['vectorizer']
        self.classifier = model_data['classifier']
        self.label_encoder = model_data['label_encoder']
        self.vocabulary = model_data['vocabulary']
        self.is_trained = model_data['is_trained']
        self.training_accuracy = model_data['training_accuracy']
        self.X_train_vectors = model_data.get('X_train_vectors')
        self.vocab_words = model_data.get('vocab_words', set())
        self.training_data = model_data.get('training_data', self.training_data)

        global food_categories, responses, food_emojis
        food_categories = model_data['food_categories']
        responses = model_data['responses']
        food_emojis = model_data['food_emojis']

        print(f"Model loaded from {filepath}")
        return self

# ====================================================
# DATA FILES - the live menu, vendor status, and saved delivery
# addresses are all loaded from real exported CSVs rather than being
# hardcoded, so updating the CSVs updates the bot without a code change.
# ====================================================
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
DISHES_CSV = os.path.join(DATA_DIR, "dishes.csv")
VENDOR_SUBSCRIPTION_CSV = os.path.join(DATA_DIR, "vendor_subscription.csv")
USER_LOCATIONS_CSV = os.path.join(DATA_DIR, "user_locations.csv")

# Generic emoji hints for whatever categories/dishes happen to be in the
# CSV - not every dish name will hit these, get_food_emoji() below falls
# back to a plain plate emoji for anything unmatched.
food_emojis = {
    "pizza": "🍕", "burger": "🍔", "pasta": "🍝", "sandwich": "🥪",
    "dosa": "🥞", "idli": "🫘", "fried rice": "🍛", "noodles": "🍜",
    "biryani": "🍗", "spicy paneer": "🧀", "chilli chicken": "🍗",
    "mutton curry": "🍖", "vindaloo": "🍖", "chicken tikka": "🍗",
    "ice cream": "🍦", "gulab jamun": "🍡", "jalebi": "🍯", "rasgulla": "🍡",
    "kheer": "🥣", "pastry": "🍰", "cake": "🎂", "brownie": "🍫", "pudding": "🍮",
    "tea": "☕", "coffee": "☕", "juice": "🧃", "cold drink": "🥤",
    "milkshake": "🥛", "lemonade": "🍋", "smoothie": "🥤", "mocktail": "🍹",
    "rice": "🍚", "meal": "🍛", "curry": "🍛", "pepsi": "🥤", "cola": "🥤",
}

CATEGORY_EMOJI_HINTS = [
    (['drink', 'juice', 'beverage', 'pepsi', 'cola', 'soda'], '🥤'),
    (['biryani'], '🍗'),
    (['sweet', 'dessert', 'jamun', 'cake', 'ice cream'], '🍦'),
    (['dosa', 'tiffin', 'idli'], '🥞'),
    (['meal', 'rice', 'curry'], '🍛'),
]


def _guess_category_emoji(name):
    low = name.lower()
    for keywords, emoji in CATEGORY_EMOJI_HINTS:
        if any(k in low for k in keywords):
            return emoji
    return '🍽️'


# Fallback menu, used ONLY if data/dishes.csv can't be found/parsed, so the
# bot still runs out of the box before the CSVs are dropped into place.
_FALLBACK_FOOD_CATEGORIES = {
    "sweet": {
        "items": ["Ice Cream", "Gulab Jamun", "Jalebi", "Rasgulla", "Kheer", "Pastry", "Cake", "Brownie", "Pudding"],
        "emoji": "🍦", "response": "🍦 Here are our delicious sweet treats:",
        "description": "Perfect for your sweet tooth!"
    },
    "spicy": {
        "items": ["Biryani", "Spicy Paneer", "Chilli Chicken", "Mutton Curry", "Spicy Noodles", "Vindaloo", "Chicken Tikka"],
        "emoji": "🌶️", "response": "🌶️ Here are our spicy dishes:",
        "description": "For those who love heat!"
    },
    "beverages": {
        "items": ["Cold Drink", "Fresh Juice", "Milkshake", "Tea", "Coffee", "Lemonade", "Smoothie", "Mocktail"],
        "emoji": "🥤", "response": "🥤 Here are our refreshing beverages:",
        "description": "Perfect to quench your thirst!"
    },
    "main_course": {
        "items": ["Pizza", "Burger", "Pasta", "Sandwich", "Dosa", "Idli", "Fried Rice", "Noodles"],
        "emoji": "🍽️", "response": "🍽️ Here are our main course items:",
        "description": "Hearty meals to fill your stomach!"
    }
}
_FALLBACK_FOOD_PRICES = {
    "pizza": 250, "burger": 150, "pasta": 160, "sandwich": 130,
    "dosa": 120, "idli": 80, "fried rice": 140, "noodles": 130,
    "biryani": 180, "spicy paneer": 170, "chilli chicken": 190,
    "mutton curry": 220, "vindaloo": 210, "chicken tikka": 200,
    "ice cream": 80, "gulab jamun": 60, "jalebi": 60, "rasgulla": 60,
    "kheer": 70, "pastry": 70, "cake": 180, "brownie": 90, "pudding": 70,
    "tea": 40, "coffee": 60, "juice": 90, "fresh juice": 90,
    "cold drink": 40, "milkshake": 100, "lemonade": 50,
    "smoothie": 110, "mocktail": 120
}


def _load_dishes_menu(csv_path):
    """Build food_categories/food_prices straight from the dishes export.
    Only APPROVED rows with a real price (>0) are actual orderable dishes -
    rows with price 0/blank are category/subcategory folders, not items.
    category_id on every row points at the dish_id of its ROOT (top-level)
    category, so resolving the category name is a single dict lookup."""
    with open(csv_path, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))

    by_id = {row['dish_id']: row for row in rows if row.get('dish_id')}

    categories = {}   # normalized key -> {"items": [...], "display_name": str}
    prices = {}        # lowercase dish name -> int price

    for row in rows:
        if (row.get('approval_status') or '').strip().upper() != 'APPROVED':
            continue
        price_str = (row.get('price') or '').strip()
        try:
            price = float(price_str)
        except ValueError:
            continue
        if price <= 0:
            continue  # a category/subcategory folder row, not a sellable dish

        name = (row.get('dish_name') or '').strip()
        if not name:
            continue

        category_id = (row.get('category_id') or '').strip()
        root_row = by_id.get(category_id) if category_id else None
        root_name = (root_row.get('dish_name').strip() if root_row and root_row.get('dish_name') else 'Other')

        key = root_name.lower()
        if key not in categories:
            categories[key] = {'items': [], 'display_name': root_name}
        if name not in categories[key]['items']:
            categories[key]['items'].append(name)

        prices.setdefault(name.lower(), int(round(price)))

    food_categories_built = {}
    for key, data in categories.items():
        emoji = _guess_category_emoji(data['display_name'])
        food_categories_built[key] = {
            "items": data['items'],
            "emoji": emoji,
            "response": f"{emoji} Here are our {data['display_name']} items:",
            "description": f"{data['display_name']} from our menu."
        }

    return food_categories_built, prices


def _load_vendor_subscriptions(csv_path):
    """Loaded as reference data only - not used to gate anything yet."""
    with open(csv_path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def _load_user_locations(csv_path):
    """Saved delivery addresses, looked up by name/phone at checkout."""
    with open(csv_path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


try:
    food_categories, food_prices = _load_dishes_menu(DISHES_CSV)
    if not food_categories:
        raise ValueError("dishes.csv produced an empty menu")
    print(f"Loaded menu from {DISHES_CSV}: {sum(len(c['items']) for c in food_categories.values())} dishes across {len(food_categories)} categories")
except Exception as e:
    print(f"[WARN] Could not load {DISHES_CSV} ({e}) - using built-in fallback menu")
    food_categories = _FALLBACK_FOOD_CATEGORIES
    food_prices = _FALLBACK_FOOD_PRICES

try:
    VENDOR_SUBSCRIPTIONS = _load_vendor_subscriptions(VENDOR_SUBSCRIPTION_CSV)
    print(f"Loaded {len(VENDOR_SUBSCRIPTIONS)} vendor subscription records")
except Exception as e:
    print(f"[WARN] Could not load {VENDOR_SUBSCRIPTION_CSV} ({e})")
    VENDOR_SUBSCRIPTIONS = []

try:
    USER_LOCATIONS = _load_user_locations(USER_LOCATIONS_CSV)
    print(f"Loaded {len(USER_LOCATIONS)} saved delivery addresses")
except Exception as e:
    print(f"[WARN] Could not load {USER_LOCATIONS_CSV} ({e})")
    USER_LOCATIONS = []

DELIVERY_FEE = 40
GST_RATE = 0.05

def get_food_price(food_name):
    key = food_name.lower().strip()
    if key in food_prices:
        return food_prices[key]
    for k, v in food_prices.items():
        if k in key or key in k:
            return v
    return 100  # fallback for anything not in the price list

def generate_bill(items):
    """Build an itemized bill for a list of ordered food names (duplicates = quantity)."""
    from collections import Counter
    counts = Counter(items)

    lines = []
    subtotal = 0
    for item, qty in counts.items():
        price = get_food_price(item)
        line_total = price * qty
        subtotal += line_total
        emoji = get_food_emoji(item)
        lines.append(f"  {emoji} {item.title()} x{qty} — ₹{price} each = ₹{line_total}")

    delivery_fee = DELIVERY_FEE if subtotal > 0 else 0
    tax = round(subtotal * GST_RATE)
    total = subtotal + delivery_fee + tax

    bill = "🧾 **Order Summary**\n\n" + "\n".join(lines)
    bill += (f"\n\n  Subtotal: ₹{subtotal}\n"
             f"  Delivery Fee: ₹{delivery_fee}\n"
             f"  GST (5%): ₹{tax}\n"
             f"  **Total: ₹{total}**")
    return bill

REORDER_WINDOW_SECONDS = 5 * 60

def _within_reorder_window():
    """True only if a previous order was confirmed within the last 5
    minutes - controls both whether we ask 'add to previous order?' and
    whether that previous order still shows up in the cart view at all."""
    t = foodbot.context.get('last_order_time')
    if not t:
        return False
    return (datetime.now() - t).total_seconds() <= REORDER_WINDOW_SECONDS


def _find_saved_address(query):
    """Look up a saved delivery address from user_locations.csv by name or
    phone number (best-effort substring match - no real auth in this demo)."""
    q = (query or '').strip().lower()
    digits = re.sub(r'\D', '', query or '')
    if not q:
        return None
    for row in USER_LOCATIONS:
        name = (row.get('name') or '').strip().lower()
        phone = re.sub(r'\D', '', row.get('phone_number') or '')
        if name and (name in q or q in name):
            return row
        if digits and phone and (digits in phone or phone in digits):
            return row
    return None


def _finalize_order():
    """Actually place the order: move cart into order_history, bill it,
    stamp the reorder-window clock, and mention the delivery address if
    one was captured at checkout."""
    items = foodbot.context['cart']
    foodbot.context['order_history'].extend(items)
    bill = generate_bill(items)
    foodbot.context['cart'] = []
    foodbot.context['just_confirmed'] = True
    foodbot.context['last_order_time'] = datetime.now()
    address_line = (f"📍 Delivering to: {foodbot.context['delivery_address']}\n\n"
                     if foodbot.context.get('delivery_address') else "")
    return f"✅ Order Confirmed! 🎉\n\n{address_line}{bill}\n\nYour food will be ready in 30-40 minutes!"


def _cart_summary():
    """Show what's currently in the cart, AND anything placed in a prior
    confirmed order WITHIN THE LAST 5 MINUTES. Past that window the old
    order is considered closed and no longer shown here - only the current
    cart matters, so nothing from an old, already-delivered order lingers
    in view."""
    from collections import Counter

    history_lines = []
    if foodbot.context['order_history'] and _within_reorder_window():
        h_counts = Counter(foodbot.context['order_history'])
        for item, qty in h_counts.items():
            emoji = get_food_emoji(item)
            history_lines.append(f"  {emoji} {item.title()} x{qty}")

    if not foodbot.context['cart']:
        if history_lines:
            return ("📦 **Previously Ordered** (already confirmed)\n" + "\n".join(history_lines) +
                    "\n\n🛒 Your current cart is empty. Tell me what you'd like to order next!")
        return "🛒 Your cart is empty, and you haven't placed any orders yet. Tell me what you'd like!"

    counts = Counter(foodbot.context['cart'])
    lines = []
    subtotal = 0
    for item, qty in counts.items():
        price = get_food_price(item)
        line_total = price * qty
        subtotal += line_total
        emoji = get_food_emoji(item)
        lines.append(f"  {emoji} {item.title()} x{qty} — ₹{line_total}")

    result = ""
    if history_lines:
        result += "📦 **Previously Ordered** (already confirmed)\n" + "\n".join(history_lines) + "\n\n"
    result += ("🛒 **Current Cart** (not yet placed)\n" + "\n".join(lines) +
               f"\n\n  Running Subtotal: ₹{subtotal}\n\n"
               f"Say **'confirm order'** to place it, or tell me another item to add.")
    return result

def get_food_emoji(food_name):
    food_lower = food_name.lower().strip()
    if food_lower in food_emojis:
        return food_emojis[food_lower]
    for key, emoji in food_emojis.items():
        if key in food_lower:
            return emoji
    return "🍽️"

# ====================================================
# RESPONSES
# ====================================================
def _build_menu_text():
    lines = ["📋 **Our Complete Menu** 🍽️\n"]
    for key, data in food_categories.items():
        items_str = ", ".join(data["items"])
        lines.append(f"{data['emoji']} **{key.title()}**: {items_str}")
    lines.append("\nWhat would you like to order? 😊")
    return "\n\n".join(lines)


def _build_price_text():
    lines = ["💰 **Our Prices** 💰\n"]
    for data in food_categories.values():
        for item in data["items"]:
            price = food_prices.get(item.lower())
            if price is not None:
                lines.append(f"{get_food_emoji(item)} {item}: ₹{price}")
    lines.append("\nWould you like to order something? 😊")
    return "\n".join(lines)


def _build_not_on_menu_text():
    return "\n".join(f"{data['emoji']} " + ", ".join(data["items"][:6]) for data in food_categories.values())


responses = {
    "greeting": [
        "Hello! 👋 Welcome to FoodBot! How can I help you today?",
        "Hi there! 😊 I'm FoodBot, your food ordering assistant!",
        "Hey! 🌟 What delicious food are you craving today?",
        "Welcome! 🍕 I'm here to take your food order!"
    ],
    "menu": [
        _build_menu_text()
    ],
    "price": [
        _build_price_text()
    ],
    "tracking": [
        "🚚 Your order is being prepared and will be delivered shortly!",
        "⏳ Your order is on the way! Estimated delivery in 15-20 minutes.",
        "🛵 The delivery driver has picked up your order! It'll arrive soon.",
        "✅ Your order has been dispatched! Please wait for delivery."
    ],
    "delivery_time": [
        "⏱️ Delivery takes approximately **30-40 minutes** from order confirmation.",
        "🕐 Standard delivery time is **30-40 minutes** for most orders.",
        "Your order will arrive in **30-40 minutes**! We'll keep you updated."
    ],
    "thanks": [
        "You're welcome! 😊 Enjoy your meal!",
        "Happy to help! 🙌 Let me know if you need anything else!",
        "Anytime! 👍 Always here to serve you!"
    ],
    "location": [
        "📍 We're located at **123 Main Street, Downtown Food District**",
        "🏪 Find us at **123 Main Street** - we're open from 8 AM to 11 PM!",
        "📍 We serve the entire city with free delivery! Our kitchen is at **Main Street 123**."
    ],
    "goodbye": [
        "Goodbye! 👋 Come back soon for more delicious food!",
        "See you later! 😊 Have a wonderful day!",
        "Take care! 🌟 Hope you enjoy your meal!"
    ],
    "cancel": [
        "❌ Your order has been cancelled successfully! We hope to serve you again.",
        "✅ Order cancelled! You're free to place a new order anytime.",
        "🔄 Order cancelled! Would you like to explore our menu again?"
    ],
    "no_order": [
        "You don't have any active orders. 😊 Would you like to place one?",
        "No active orders found. Ready to order something delicious? 🍽️"
    ],
    "complaint": [
        "We're sorry to hear that! 😟 Can you tell us more about the issue?",
        "I apologize for the inconvenience. Let me know what went wrong.",
        "So sorry about that! 🥺 Let us make it right for you."
    ],
    "recommendation": [
        "Our top recommendation is **Spicy Biryani** 🌶️ - a customer favorite!",
        "I'd suggest **Pizza Margherita** 🍕 - it's always a hit!",
        "For sweet lovers, **Gulab Jamun** 🍦 is a must-try!"
    ],
    "order": [
        "Great, I can help with that! 😊 Tell me what you'd like, or say 'menu' to see all options."
    ],
    "confirm": [
        "✅ Order confirmed for **{food}**! 🎉\n\nYour food will be ready in 30-40 minutes!",
        "🎉 Great! Your order for **{food}** has been placed successfully!",
        "✅ Done! **{food}** is confirmed and being prepared!",
        "👍 Order placed for **{food}**! Thank you for ordering with us!"
    ],
    "deny": [
        "👍 No problem! Let me know if you change your mind.",
        "😊 No worries! I'm here if you want to order something else.",
        "Okay! 😊 Just tell me what you'd like to order."
    ],
    "default": [
        "I'm here to help with food orders! 🍽️ What would you like?",
        "Let's focus on food! What would you like to order? 😊",
        "I can help with menu, prices, orders, tracking, and more! 🍕"
    ]
}

# ====================================================
# INITIALIZE MODEL
# ====================================================
print("Initializing FoodBot...")
print("=" * 50)

foodbot = FoodBot()
accuracy = foodbot.train()

MODEL_FILE = "foodbot_model.pkl"
foodbot.save_model(MODEL_FILE)  # always retrain+resave on startup while you're iterating

# ====================================================
# PER-SESSION CONTEXT
# ====================================================
# foodbot.context used to be one dict shared by every caller. That's fine
# for a single local user testing in a terminal, but this server now needs
# to handle multiple logged-in users at once (one Spring Boot ChatSession
# per browser tab), so each sessionId gets its own isolated context here,
# and every request swaps the right one into foodbot.context before running
# chatbot_response() - nothing in that function needs to change.
_session_contexts = {}
_session_lock = threading.Lock()


def _new_context():
    return {
        'last_food': None,
        'multi_pending': [],
        'cart': [],
        'order_history': [],
        'awaiting_confirmation': False,
        'awaiting_order_review': False,
        'awaiting_reorder_choice': False,
        'awaiting_delivery_address': False,
        'delivery_address': None,
        'reorder_candidate': [],
        'just_confirmed': False,
        'last_order_time': None,
        'session_active': True
    }


def _get_session_context(session_id):
    session_id = str(session_id) if session_id else "default"
    with _session_lock:
        if session_id not in _session_contexts:
            _session_contexts[session_id] = _new_context()
        return _session_contexts[session_id]

# ====================================================
# MAIN CHATBOT FUNCTION
# ====================================================
def _all_food_items():
    items = []
    for cat_data in food_categories.values():
        items.extend([item.lower() for item in cat_data["items"]])
    return items


def _general_interrupt_response(text):
    """Check for a clearly different question (menu/price/tracking/etc.) —
    deliberately excludes vague category words (sweet/spicy/drink/etc.)
    since those can appear INSIDE real item names ('cold drink', 'spicy
    paneer') and would wrongly hijack a real order. Category fallback is
    handled separately, only once food-item detection has already failed."""
    if "menu" in text or "what do you have" in text or "show items" in text:
        return random.choice(responses["menu"])
    if "price" in text or "cost" in text or "how much" in text or "rate" in text:
        return random.choice(responses["price"])
    if "track" in text or "status" in text or "where is" in text or "where's" in text:
        return random.choice(responses["tracking"]) if foodbot.context['order_history'] else random.choice(responses["no_order"])
    if "delivery" in text or "how long" in text:
        return random.choice(responses["delivery_time"]) if foodbot.context['order_history'] else random.choice(responses["no_order"])
    if "location" in text or "address" in text or "where are you" in text:
        return random.choice(responses["location"])
    if "thank" in text:
        return random.choice(responses["thanks"])
    if "bye" in text or "goodbye" in text or "see you" in text:
        return random.choice(responses["goodbye"])
    if "recommend" in text or "suggest" in text or "what should i eat" in text:
        return random.choice(responses["recommendation"])
    if "complaint" in text or "bad food" in text or "problem" in text:
        return random.choice(responses["complaint"])
    return None


def _category_interrupt_response(text):
    """Only checked AFTER real food-item detection has failed, so a message
    like 'add 3 cold drink' resolves to the actual Cold Drink item instead
    of getting hijacked here just because it contains the word 'drink'.
    Category names are whatever actually came from dishes.csv, matched
    directly by name, plus a few generic aliases (sweet/spicy/drinks/meal)
    mapped onto whichever loaded category best fits, if any."""
    for key in food_categories:
        if key in text:
            return _category_response(key)

    generic_aliases = {
        'sweet': ['sweet', 'dessert'],
        'spicy': ['spicy', 'masala', 'hot food'],
        'drink': ['drink', 'beverage', 'thirsty'],
        'meal': ['meal', 'main course', 'main dish'],
    }
    for hint, keywords in generic_aliases.items():
        if any(k in text for k in keywords):
            for key in food_categories:
                if hint in key:
                    return _category_response(key)
    return None


def _interrupt_response(text):
    """Back-compat combined check, used only where we truly want the OLD
    all-in-one behavior (e.g. deciding whether to show a reminder)."""
    return _general_interrupt_response(text) or _category_interrupt_response(text)


def fuzzy_match_food(text, all_food_items, cutoff=0.72):
    """Catch near-misses like 'idly' -> 'idli' that substring matching and
    the word-level typo corrector both miss (whole phrase similarity
    instead of single-word), still 100% local (difflib, stdlib only)."""
    words = text.split()
    best_item, best_score = None, 0.0
    for item in all_food_items:
        item_word_count = len(item.split())
        for i in range(len(words)):
            candidate = " ".join(words[i:i + item_word_count])
            if not candidate:
                continue
            score = difflib.SequenceMatcher(None, candidate, item).ratio()
            if score > best_score:
                best_score = score
                best_item = item
    if best_score >= cutoff:
        return best_item, best_score
    return None, best_score


def _find_all_foods(text, all_food_items):
    """Find every distinct menu item mentioned in one message (not just the
    first match), so 'I want biryani and cake' catches both instead of
    silently dropping whichever item happens to come first in the list.
    Longer names are matched first and their text CONSUMED before shorter
    ones are checked, so a standalone item like 'Dosa' doesn't also get
    double-counted just because it's a substring of 'Masala Dosa'."""
    sorted_items = sorted(all_food_items, key=lambda x: -len(x))
    found = []
    working = text
    for item in sorted_items:
        if item in working:
            found.append(item)
            working = working.replace(item, ' ')
    found.sort(key=lambda f: text.find(f))
    return found


def _find_all_foods_fuzzy(text, all_food_items):
    """Exact substring matches first, then fuzzy-match whatever text is left
    over - so a typo mixed in with correctly-spelled items ('pisza and 3
    dosa') still gets caught, not just when the WHOLE message is a typo."""
    exact = _find_all_foods(text, all_food_items)
    remaining = text
    for item in exact:
        remaining = remaining.replace(item, ' ')

    found = list(exact)
    for _ in range(4):
        fuzzy_item, score = fuzzy_match_food(remaining, all_food_items, cutoff=0.72)
        if not fuzzy_item or fuzzy_item in found:
            break
        found.append(fuzzy_item)
        span = _locate_item_span(remaining, fuzzy_item)
        if not span:
            break
        words = remaining.split()
        remaining = " ".join(words[:span[0]] + words[span[1]:])

    found.sort(key=lambda f: text.find(f) if f in text else len(text))
    return found


def _multi_pending_prompt(items):
    from collections import Counter
    counts = Counter(items)
    parts = []
    for item, qty in counts.items():
        emoji = get_food_emoji(item)
        label = f"{qty}x **{item.title()}**" if qty > 1 else f"**{item.title()}**"
        parts.append(f"{label} {emoji}")
    if len(parts) == 1:
        joined = parts[0]
    elif len(parts) == 2:
        joined = f"{parts[0]} and {parts[1]}"
    else:
        joined = ", ".join(parts[:-1]) + f", and {parts[-1]}"
    return f"{joined} sound delicious! 😋\n\nShould I add all of these to your cart?"


def _format_item_list(items):
    """Aggregate a flat list of item names (with repeats = quantity) into a
    display string like '3x Mocktail, Cake'."""
    from collections import Counter
    counts = Counter(items)
    parts = []
    for item, qty in counts.items():
        parts.append(f"{qty}x {item.title()}" if qty > 1 else item.title())
    return ", ".join(parts)


NUMBER_WORDS = {'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
                 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10}


def _locate_item_span(text, item):
    """Find the token span that best refers to `item`, tolerating merged/
    typo'd words like 'icecreams' or 'icecream' that plain substring/exact
    token matching misses. Returns (start, end) token indices, or None."""
    tokens = text.split()
    item_tokens = item.split()
    n = len(item_tokens)
    for i in range(len(tokens) - n + 1):
        if tokens[i:i + n] == item_tokens:
            return (i, i + n)
    best_span, best_score = None, 0.0
    for width in range(1, n + 2):
        for i in range(len(tokens) - width + 1):
            candidate = " ".join(tokens[i:i + width])
            score = difflib.SequenceMatcher(None, candidate, item).ratio()
            if score > best_score:
                best_score, best_span = score, (i, i + width)
    if best_score >= 0.72:
        return best_span
    return None


def _quantity_for_item(text, item):
    """Look for a digit or number-word near an item mention, e.g.
    'mocktails 3', 'three mocktails', or 'add 4 quantity of icecream' -> 3/4.
    Checks the CLOSEST token on each side first (nearest before farther),
    so in a list like '2 burgers, 1 pizza' the '1' attaches to pizza and
    not the '2' meant for burgers three tokens away."""
    tokens = text.split()
    span = _locate_item_span(text, item)
    if not span:
        return 1
    start, end = span
    before = list(reversed(tokens[max(0, start - 3):start]))  # nearest first
    after = tokens[end:end + 3]  # already nearest first
    for before_tok, after_tok in zip_longest(before, after):
        for tok in (before_tok, after_tok):
            if tok is None:
                continue
            if tok.isdigit() and 1 <= int(tok) <= 20:
                return int(tok)
            if tok in NUMBER_WORDS:
                return NUMBER_WORDS[tok]
    return 1


def _expand_with_quantities(text, distinct_items):
    """Turn ['mocktail'] + text 'mocktails 3' into ['mocktail']*3, so the
    existing Counter-based cart/bill logic naturally treats repeats as
    quantity without any other code needing to change."""
    expanded = []
    for item in distinct_items:
        qty = _quantity_for_item(text, item)
        expanded.extend([item] * qty)
    return expanded


ORDER_INTENT_PHRASES = ['order', 'i want', 'give me', 'get me', 'would like',
                         "i'll have", 'need', 'buy', 'craving', 'add', 'please',
                         'can i get', 'can i have', 'i will have', 'pack',
                         'send me', 'bring me', 'make me']
_FILLER_WORDS = {"i", "want", "to", "order", "give", "me", "some", "a", "an",
                  "the", "please", "would", "like", "get", "need", "can",
                  "you", "for", "food", "lets", "let", "us", "buy", "have",
                  "should", "one", "il", "ill", "add", "too", "with", "also",
                  "and", "plus", "more", "cart", "my", "but", "this", "that",
                  "okay", "ok", "still", "then", "now", "yes", "yeah", "yep",
                  "yup", "no", "sure", "confirm", "quantity", "of", "pls",
                  "plz", "just", "remove", "cancel", "delete", "take", "out"}


def _extract_candidate_item(text):
    tokens = [t for t in text.split() if t not in _FILLER_WORDS and not t.isdigit()]
    return " ".join(tokens).strip()


CATEGORY_KEYWORDS = {}
for _cat_key in food_categories:
    _kws = [_cat_key]
    if 'sweet' in _cat_key or 'dessert' in _cat_key:
        _kws += ['sweet', 'dessert']
    if 'spicy' in _cat_key:
        _kws += ['spicy', 'masala']
    if 'drink' in _cat_key:
        _kws += ['drink', 'beverage', 'thirsty']
    if 'meal' in _cat_key or 'main' in _cat_key:
        _kws += ['meal', 'main course', 'main dish']
    CATEGORY_KEYWORDS[_cat_key] = _kws
del _cat_key, _kws


def _extra_food_signal(text, exclude_food=None):
    """Look for a SECOND thing mentioned in the same message, on top of
    whatever the primary yes/no/interrupt handling already covered.
    Returns ('category', name) | ('food', name) | ('unknown', name) | None.
    Real food-item matches are checked BEFORE generic category words, since
    a specific item ('cold drink') should win over a vague category hit
    ('drink') that just happens to be a substring of it."""
    all_food_items = _all_food_items()
    for food in all_food_items:
        if food in text and food != exclude_food:
            return ('food', food)

    fuzzy_item, score = fuzzy_match_food(text, all_food_items)
    if fuzzy_item:
        if fuzzy_item == exclude_food:
            # This is just a restatement/quantity update of the item already
            # being handled (e.g. "add 4 icecreams" while confirming Ice
            # Cream) - not a second, different thing to flag.
            return None
        if score >= 0.72:
            return ('food', fuzzy_item)

    for cat, kws in CATEGORY_KEYWORDS.items():
        if any(k in text for k in kws):
            return ('category', cat)

    if any(p in text for p in ORDER_INTENT_PHRASES):
        candidate = _extract_candidate_item(text)
        if candidate and len(candidate) > 2:
            return ('unknown', candidate)

    return None


def _leftover_unmatched_text(text, matched_items):
    """After matching known items out of a message, is there still ordering
    language left over pointing at something we don't carry? Used to flag
    off-menu items mixed into an otherwise-valid multi-item order, instead
    of silently dropping them."""
    tokens = text.split()
    consumed = [False] * len(tokens)
    for item in matched_items:
        span = _locate_item_span(text, item)
        if span:
            for i in range(span[0], span[1]):
                if 0 <= i < len(tokens):
                    consumed[i] = True
    leftover_tokens = [t for i, t in enumerate(tokens)
                        if not consumed[i] and t not in _FILLER_WORDS and not t.isdigit()]
    leftover = " ".join(leftover_tokens).strip()
    return leftover if len(leftover) > 2 else None


def chatbot_response(user_input):
    global foodbot

    raw_text = user_input.lower().strip()
    # Normalize quantity shorthand like "13x", "x13", "13nos", "qty:13"
    # into a clean standalone number BEFORE punctuation gets stripped,
    # so "13x Chilli Chicken" doesn't collapse into an unrecognized "13x" token.
    raw_text = re.sub(r'(\d+)\s*x\b', r'\1 ', raw_text)
    raw_text = re.sub(r'\bx\s*(\d+)', r'\1 ', raw_text)
    raw_text = re.sub(r'(\d+)\s*(nos|pcs|pieces|qty)\b', r'\1 ', raw_text)
    raw_text = re.sub(r'[^a-z0-9\s]', ' ', raw_text); raw_text = re.sub(r'\s+', ' ', raw_text).strip()

    # NEW: correct likely typos/variants before anything else
    text = foodbot.correct_typos(raw_text)

    print(f"\n[DEBUG] User: {raw_text} -> corrected: {text}")

    # ===== STEP 0: Show cart - always answer this directly, never let it
    # fall into yes/no or the ML fallback (both used to misfire on "cart") =====
    SHOW_CART_PATTERNS = ['show cart', 'show my cart', 'view cart', 'my cart',
                           "what's in my cart", 'whats in my cart', 'cart status',
                           'view my cart', 'see my cart', 'check my cart',
                           'show the cart', 'whats in cart']
    if any(p in text for p in SHOW_CART_PATTERNS):
        return _cart_summary()

    # ===== STEP 1: Cancel/remove a specific item, or cancel the whole order =====
    # Two flavors: explicit removal language ("cancel"/"remove") and
    # negation language ("I don't want X", "I didn't ask for X") - both
    # need to be caught here, BEFORE food-item detection, or a sentence
    # like "I don't want gulab jamun" gets misread as a fresh order for
    # gulab jamun instead of a decline.
    REMOVAL_TRIGGERS = ['cancel', 'remove', 'delete', 'take out']
    NEGATION_TRIGGERS = ["don't want", "dont want", "didn't ask", "didnt ask",
                          "dint ask", "do not want", "not want", "never wanted",
                          "didn't want", "didnt want", "don't need", "dont need",
                          "don't order", "dont order", "no need"]
    CANCEL_TRIGGERS = REMOVAL_TRIGGERS + NEGATION_TRIGGERS
    if any(t in text for t in CANCEL_TRIGGERS):
        is_explicit_removal = any(t in text for t in REMOVAL_TRIGGERS)
        all_food_items = _all_food_items()
        # Find EVERY item named in the message (not just one) so "remove 2
        # dosa 4 karam dosa 1 egg dosa" handles all three, each with its
        # own quantity, instead of only ever acting on the first match.
        matched = _find_all_foods_fuzzy(text, all_food_items)

        if matched:
            # Was the (single) pending confirmation one of these items?
            pending = foodbot.context.get('last_food')
            if (foodbot.context.get('awaiting_confirmation') and pending
                    and pending in matched and len(matched) == 1):
                foodbot.context['awaiting_confirmation'] = False
                foodbot.context['last_food'] = None
                return f"👍 No problem, won't add **{pending.title()}**."

            removed_notes = []
            not_found = []
            for item in matched:
                qty_requested = _quantity_for_item(text, item)

                removed_from_cart = 0
                while item in foodbot.context['cart'] and removed_from_cart < qty_requested:
                    foodbot.context['cart'].remove(item)
                    removed_from_cart += 1

                if removed_from_cart > 0:
                    qty_note = f"{removed_from_cart}x " if removed_from_cart > 1 else ""
                    short = f" (only {removed_from_cart} were in your cart)" if removed_from_cart < qty_requested else ""
                    removed_notes.append(f"{qty_note}**{item.title()}**{short} from cart")
                    continue

                removed_from_order = 0
                while item in foodbot.context['order_history'] and removed_from_order < qty_requested:
                    foodbot.context['order_history'].remove(item)
                    removed_from_order += 1

                if removed_from_order > 0:
                    qty_note = f"{removed_from_order}x " if removed_from_order > 1 else ""
                    removed_notes.append(f"{qty_note}**{item.title()}** from your placed order")
                else:
                    not_found.append(item.title())

            if removed_notes:
                summary = "❌ Removed " + "; ".join(removed_notes) + ".\n\n" + _cart_summary()
                if not_found:
                    summary += f"\n\n(Didn't find {', '.join(not_found)} in your cart or recent order.)"
                return summary

            if not_found:
                if is_explicit_removal:
                    return f"You don't have **{', '.join(not_found)}** in your cart or recent order right now. 🤔"
                return f"👍 Got it, won't add **{', '.join(not_found)}**."

        elif "order" in text and is_explicit_removal:
            if foodbot.context['order_history']:
                cancelled = foodbot.context['order_history'].pop()
                foodbot.context['last_food'] = None
                foodbot.context['awaiting_confirmation'] = False
                return f"❌ Your order for **{cancelled.title()}** has been cancelled!\n\nWould you like to order something else? 🍕"
            else:
                return random.choice(responses["no_order"])

        elif is_explicit_removal:
            # Explicit "remove"/"cancel X" but X isn't even a menu item we
            # recognize - say so instead of silently falling through to an
            # unrelated generic reply.
            candidate = _extract_candidate_item(text)
            if candidate:
                return f"You don't have **{candidate.title()}** in your cart or recent order right now. 🤔"

    # ===== STEP 1.5: Waiting on final "are you sure?" before placing order =====
    if foodbot.context.get('awaiting_order_review'):
        review_yes = ['yes', 'yeah', 'ok', 'sure', 'okay', 'yep', 'yup',
                      'confirm', 'go ahead', 'i confirm', 'place it', 'do it']
        review_no = ['no', 'nope', 'not now', 'cancel', 'wait', 'hold on', 'not yet']
        if any(p in text for p in review_yes):
            foodbot.context['awaiting_order_review'] = False
            if foodbot.context.get('delivery_address'):
                return _finalize_order()
            foodbot.context['awaiting_delivery_address'] = True
            return ("📍 Almost there — which name or phone number should I look up "
                    "for your delivery address? (or just type the address directly)")
        elif any(p in text for p in review_no):
            foodbot.context['awaiting_order_review'] = False
            return "👍 No problem, your cart is still saved. Add more items or say 'confirm order' whenever you're ready."
        else:
            return "Are you sure you want to place this order? 🤔 Say 'yes' to confirm or 'no' to keep shopping."

    # ===== STEP 1.55: Waiting on a delivery address before finalizing =====
    if foodbot.context.get('awaiting_delivery_address'):
        found = _find_saved_address(user_input)
        if found:
            foodbot.context['delivery_address'] = found['address']
            foodbot.context['awaiting_delivery_address'] = False
            return (f"📍 Found it — delivering to **{found.get('name', '').title()}**: "
                    f"{found['address']}\n\n{_finalize_order()}")
        # No saved match - treat whatever they typed as the address directly,
        # as long as it's not just a stray "yes"/empty reply.
        candidate_address = user_input.strip()
        if len(candidate_address) > 4:
            foodbot.context['delivery_address'] = candidate_address
            foodbot.context['awaiting_delivery_address'] = False
            return f"📍 Got it, delivering to: {candidate_address}\n\n{_finalize_order()}"
        return ("I couldn't find a saved address for that. Please type a name/phone "
                "on file, or just type your delivery address directly. 📍")

    # ===== STEP 1.6: Waiting on "new order or add to previous order?" =====
    if foodbot.context.get('awaiting_reorder_choice'):
        candidate_items = foodbot.context.get('reorder_candidate') or []
        if any(w in text for w in ['new', 'fresh', 'separate']):
            foodbot.context['awaiting_reorder_choice'] = False
            foodbot.context['reorder_candidate'] = []
            if len(candidate_items) >= 2:
                foodbot.context['multi_pending'] = candidate_items
                foodbot.context['awaiting_confirmation'] = True
                return "Starting a fresh order! 🆕\n\n" + _multi_pending_prompt(candidate_items)
            food = candidate_items[0] if candidate_items else None
            if food:
                foodbot.context['last_food'] = food
                foodbot.context['awaiting_confirmation'] = True
                emoji = get_food_emoji(food)
                return f"Starting a fresh order! 🆕\n\n{food.title()} {emoji} sounds delicious! 😋\n\nShould I add **{food.title()}** to your cart?"
        elif any(w in text for w in ['previous', 'same', 'last', 'existing', 'old']):
            foodbot.context['awaiting_reorder_choice'] = False
            foodbot.context['reorder_candidate'] = []
            foodbot.context['order_history'].extend(candidate_items)
            names = _format_item_list(candidate_items)
            return f"👍 Added **{names}** to your previous order! We'll include it with your delivery."
        else:
            names = _format_item_list(candidate_items)
            return (f"Just to confirm — should **{names}** start a **new order**, "
                    f"or be added to your **previous order**? (reply 'new' or 'previous')")

    # ===== STEP 2: Awaiting confirmation to ADD TO CART (not to place order) =====
    if foodbot.context.get('awaiting_confirmation', False):
        pending = foodbot.context.get('last_food')
        multi = foodbot.context.get('multi_pending') or []

        yes_patterns = ['yes', 'yeah', 'ok', 'sure', 'okay', 'yep', 'yup',
                       'confirm', 'go ahead', 'please', 'i confirm',
                       'add to cart', 'add it', 'add this', 'add',
                       'put it in cart', 'put in cart', 'cart it',
                       'add to my cart', 'sounds good', 'that works', 'do it']
        no_patterns = ['no', 'nope', 'not now', 'later', 'no thanks',
                      'nevermind', 'forget it', 'cancel', 'deny',
                      "don't want", "dont want", "don't add", "dont add",
                      'not interested', 'skip it', 'skip this', "i said no",
                      "didn't ask", "didnt ask", 'stop', "won't need it"]

        # Check yes/no FIRST - this handles the pending item(s) - then look
        # at whatever ELSE is in the same message (a category, another food,
        # something not on the menu) so nothing said gets silently dropped.
        if any(p in text for p in yes_patterns):
            if multi:
                foodbot.context['cart'].extend(multi)
                foodbot.context['multi_pending'] = []
                foodbot.context['awaiting_confirmation'] = False
                foodbot.context['last_food'] = None
                count = len(foodbot.context['cart'])
                plural = "item" if count == 1 else "items"
                names = _format_item_list(multi)
                return (f"🛒 Added **{names}** to your cart! ({count} {plural} in cart)\n\n"
                        f"Tell me another food to add more, or say **'confirm order'** to place it.")

            food = pending or 'your order'
            qty = _quantity_for_item(text, food) if pending else 1
            foodbot.context['cart'].extend([food] * qty)
            foodbot.context['awaiting_confirmation'] = False
            foodbot.context['last_food'] = None
            count = len(foodbot.context['cart'])
            plural = "item" if count == 1 else "items"
            qty_label = f"{qty}x {food.title()}" if qty > 1 else food.title()
            base = (f"🛒 Added **{qty_label}** to your cart! "
                    f"({count} {plural} in cart)\n\n")

            extra = _extra_food_signal(text, exclude_food=food)
            if extra:
                kind, payload = extra
                if kind == 'category':
                    return base + _category_response(payload) + "\nWould you like to add any of these too?"
                if kind == 'food':
                    foodbot.context['last_food'] = payload
                    foodbot.context['awaiting_confirmation'] = True
                    emoji = get_food_emoji(payload)
                    return base + f"{payload.title()} {emoji} sounds delicious too! 😋\n\nShould I add **{payload.title()}** to your cart?"
                if kind == 'unknown':
                    return base + f"😔 By the way, **{payload.title()}** isn't on our menu - say 'menu' to see everything we offer.\n\nSay **'confirm order'** whenever you're ready to place it."
            return base + "Tell me another food to add more, or say **'confirm order'** to place it."

        elif any(p in text for p in no_patterns):
            foodbot.context['last_food'] = None
            foodbot.context['multi_pending'] = []
            foodbot.context['awaiting_confirmation'] = False
            extra = _extra_food_signal(text)
            if extra and extra[0] == 'food':
                food = extra[1]
                foodbot.context['last_food'] = food
                foodbot.context['awaiting_confirmation'] = True
                emoji = get_food_emoji(food)
                return f"No problem, skipping that. 👍\n\n{food.title()} {emoji} sounds delicious! 😋\n\nShould I add **{food.title()}** to your cart?"
            return random.choice(responses["deny"])

        # If the user asks something else entirely (price, menu, location...)
        # answer that directly instead of forcing it into yes/no, and keep
        # the pending item so they can still respond to it afterward.
        # (General questions only here - category words are checked further
        # below, AFTER we've tried to find a real item, same reasoning as
        # the main flow: "add 3 cold drink" should resolve to the actual
        # item, not the word "drink" hijacking it into a category listing.)
        interrupt = _general_interrupt_response(text)
        if interrupt:
            reminder = (f"\n\n(Still waiting on you — should I add "
                        f"**{pending.title()}** to your cart? Say 'yes' or 'no'.)") if pending else (
                        f"\n\n(Still waiting on you — should I add those items to your cart? Say 'yes' or 'no'.)" if multi else "")
            return interrupt + reminder

        # Did they re-specify quantities or name (possibly new, possibly
        # misspelled) food items instead of a plain yes/no? Re-parse the
        # WHOLE message as a fresh mini-order and merge it into whatever
        # was already pending - this is what lets someone correct
        # "13x Chilli Chicken, 12x Burger, 6x Pasta" after the bot only
        # caught it as qty 1 the first time, instead of that correction
        # silently falling through to a generic reminder.
        all_food_items = _all_food_items()
        fresh_found = _find_all_foods_fuzzy(text, all_food_items)
        fresh_expanded = _expand_with_quantities(text, fresh_found) if fresh_found else []

        if fresh_expanded:
            from collections import Counter
            already_pending = multi if multi else ([pending] if pending else [])
            merged_counts = Counter(already_pending)
            new_counts = Counter(fresh_expanded)
            for item, qty in new_counts.items():
                merged_counts[item] = qty  # the newly stated quantity replaces the old guess
            merged_list = []
            for item, qty in merged_counts.items():
                merged_list.extend([item] * qty)

            foodbot.context['multi_pending'] = merged_list
            foodbot.context['last_food'] = None
            foodbot.context['awaiting_confirmation'] = True

            leftover = _leftover_unmatched_text(text, fresh_found)
            note = (f"\n\n😔 (Couldn't find **{leftover.title()}** on our menu — "
                    f"say 'menu' to see everything we offer. Everything else above is still queued up.)") if leftover else ""
            return _multi_pending_prompt(merged_list) + note

        # A category word ("sweet", "drinks"...) with no specific item found
        category_interrupt = _category_interrupt_response(text)
        if category_interrupt:
            reminder = (f"\n\n(Still waiting on you — should I add "
                        f"**{pending.title()}** to your cart? Say 'yes' or 'no'.)") if pending else (
                        f"\n\n(Still waiting on you — should I add those items to your cart? Say 'yes' or 'no'.)" if multi else "")
            return category_interrupt + reminder

        # They tried to order something that simply isn't on the menu
        if any(p in text for p in ORDER_INTENT_PHRASES):
            candidate = _extract_candidate_item(text)
            if candidate:
                reminder = (f"\n\n(By the way — should I still add **{pending.title()}** "
                            f"to your cart? Say 'yes' or 'no'.)") if pending else (
                            f"\n\n(By the way — should I still add those items to your cart? Say 'yes' or 'no'.)" if multi else "")
                return f"😔 Sorry, **{candidate.title()}** isn't on our menu.{reminder}"

        # Unseen phrasing - fall back to nearest-neighbor, but only decide
        # between "add to cart" vs "don't add" so it can't wander into an
        # unrelated intent mid-confirmation.
        intent, score = foodbot.nearest_neighbor_intent(text, threshold=0.35)
        if intent == "confirm":
            if multi:
                foodbot.context['cart'].extend(multi)
                foodbot.context['multi_pending'] = []
                foodbot.context['awaiting_confirmation'] = False
                foodbot.context['last_food'] = None
                count = len(foodbot.context['cart'])
                plural = "item" if count == 1 else "items"
                names = _format_item_list(multi)
                return (f"🛒 Added **{names}** to your cart! ({count} {plural} in cart)\n\n"
                        f"Tell me another food to add more, or say **'confirm order'** to place it.")
            food = pending or 'your order'
            qty = _quantity_for_item(text, food) if pending else 1
            foodbot.context['cart'].extend([food] * qty)
            foodbot.context['awaiting_confirmation'] = False
            foodbot.context['last_food'] = None
            count = len(foodbot.context['cart'])
            plural = "item" if count == 1 else "items"
            qty_label = f"{qty}x {food.title()}" if qty > 1 else food.title()
            return (f"🛒 Added **{qty_label}** to your cart! "
                    f"({count} {plural} in cart)\n\n"
                    f"Tell me another food to add more, or say **'confirm order'** to place it.")
        elif intent == "deny":
            foodbot.context['last_food'] = None
            foodbot.context['multi_pending'] = []
            foodbot.context['awaiting_confirmation'] = False
            return random.choice(responses["deny"])

        if multi:
            names = _format_item_list(multi)
            return f"Should I add **{names}** to your cart? 🤔\n\nSay 'yes' to add them, or 'no' to skip."
        return f"Should I add **{pending.title() if pending else 'that'}** to your cart? 🤔\n\nSay 'yes' to add it, or 'no' to skip."

    # ===== STEP 2.5: Explicit order placement (asks for final confirmation) =====
    place_order_patterns = [
        'confirm order', 'confirm my order', 'confirm the order',
        'place order', 'place my order', 'checkout', 'check out',
        'proceed to checkout', 'finalize order', 'submit order',
        'complete order', "confirm it", 'confirm now'
    ]
    if any(p in text for p in place_order_patterns):
        if foodbot.context['cart']:
            bill_preview = generate_bill(foodbot.context['cart'])
            foodbot.context['awaiting_order_review'] = True
            return (f"{bill_preview}\n\nAre you sure you want to place this order? "
                    f"Say 'yes' to confirm or 'no' to keep shopping.")
        else:
            return "Your cart is empty! 🛒 Tell me what you'd like to order first, then say 'confirm order' once it's in your cart."

    # ===== STEP 3: An unrelated question (menu/price/location/etc. only -
    # category words like "sweet"/"drink" are deliberately NOT checked here,
    # so they don't hijack a message that names a real item like "cold drink") =====
    interrupt = _general_interrupt_response(text)
    if interrupt:
        return interrupt

    # ===== STEP 4: Explicit or fuzzy-matched food item(s), with quantities =====
    all_food_items = _all_food_items()

    found_items = _find_all_foods_fuzzy(text, all_food_items)
    fuzzy_score = 0.0

    if found_items:
        expanded_items = _expand_with_quantities(text, found_items)
    else:
        fuzzy_item, fuzzy_score = fuzzy_match_food(text, all_food_items)
        expanded_items = [fuzzy_item] * _quantity_for_item(text, fuzzy_item) if fuzzy_item else []

    if expanded_items:
        # Cart was just emptied by a completed order. Only ask "new vs
        # previous order" if that order was confirmed within the last 5
        # minutes - past that, just treat this as a fresh order silently,
        # no prompt, and the old order stops appearing in the cart view too.
        if foodbot.context.get('just_confirmed') and not foodbot.context['cart']:
            if _within_reorder_window():
                foodbot.context['just_confirmed'] = False
                foodbot.context['reorder_candidate'] = expanded_items
                foodbot.context['awaiting_reorder_choice'] = True
                names = _format_item_list(expanded_items)
                return (f"🎉 You just placed an order! Would you like **{names}** to start a "
                        f"**fresh order**, or should I add it to your **previous order**? "
                        f"(reply 'new' or 'previous')")
            else:
                foodbot.context['just_confirmed'] = False
                # falls through below and is treated as an ordinary fresh order

        if len(expanded_items) >= 2:
            foodbot.context['multi_pending'] = expanded_items
            foodbot.context['last_food'] = None
            foodbot.context['awaiting_confirmation'] = True
            leftover = _leftover_unmatched_text(text, found_items)
            note = (f"\n\n😔 (Couldn't find **{leftover.title()}** on our menu — "
                    f"say 'menu' to see everything we offer. Everything else above is still queued up.)") if leftover else ""
            return _multi_pending_prompt(expanded_items) + note

        detected_food = expanded_items[0]
        foodbot.context['last_food'] = detected_food
        foodbot.context['awaiting_confirmation'] = True
        emoji = get_food_emoji(detected_food)
        note = f" (did you mean **{detected_food.title()}**?)" if 0 < fuzzy_score < 0.99 else ""
        leftover = _leftover_unmatched_text(text, found_items) if found_items else None
        leftover_note = (f"\n\n😔 (Couldn't find **{leftover.title()}** on our menu — "
                          f"say 'menu' to see everything we offer.)") if leftover else ""
        return f"{detected_food.title()} {emoji}{note} sounds delicious! 😋\n\nShould I add **{detected_food.title()}** to your cart?{leftover_note}"

    # ===== STEP 4.5: Vague category word ("sweet", "drinks"...) with no
    # specific item named - only reached once real item detection above
    # has already failed to find anything =====
    category_interrupt = _category_interrupt_response(text)
    if category_interrupt:
        return category_interrupt

    # ===== STEP 5: They tried to order something we don't have =====
    if any(p in text for p in ORDER_INTENT_PHRASES):
        candidate = _extract_candidate_item(text)
        if candidate and len(candidate) > 2:
            return (f"😔 Sorry, **{candidate.title()}** isn't on our menu.\n\n"
                    f"Here's what we do have:\n"
                    f"{_build_not_on_menu_text()}\n\n"
                    f"Would you like one of these instead? 😊")

    # ===== STEP 5.5: A near-miss - didn't clear the fuzzy-match bar, but
    # something in the message resembles a food word closely enough that
    # falling through to "menu" repeatedly would be more confusing than
    # just asking directly. =====
    near_fuzzy_item, near_score = fuzzy_match_food(text, all_food_items, cutoff=0.5)
    if near_fuzzy_item and near_score < 0.72:
        return (f"🤔 Did you mean **{near_fuzzy_item.title()}**? That's not quite "
                f"what you typed, so just checking before I add anything - "
                f"or say 'menu' to see everything we offer.")

    # ===== STEP 6: Remaining direct keyword shortcuts =====
    if "hungry" in text or "starving" in text or "craving" in text:
        return random.choice(responses["order"])

    # ===== STEP 7: ML classifier =====
    try:
        intent, confidence = foodbot.predict(text)
        print(f"[DEBUG] Classifier intent: {intent} ({confidence:.2f})")
        if confidence > 0.40:
            return _respond_for_intent(intent)
    except Exception as e:
        print(f"[ERROR] classifier: {e}")

    # ===== STEP 8: Nearest-neighbor fallback =====
    # Classifier wasn't confident. Instead of jumping straight to the generic
    # default reply, compare against every training phrase directly - this
    # catches paraphrases that don't cleanly fall into the classifier's
    # decision boundary but are still close to something we know.
    try:
        intent, score = foodbot.nearest_neighbor_intent(text, threshold=0.30)
        print(f"[DEBUG] Nearest-neighbor intent: {intent} ({score:.2f})")
        if intent:
            return _respond_for_intent(intent)
    except Exception as e:
        print(f"[ERROR] nearest neighbor: {e}")

    # ===== STEP 9: Final default =====
    category_hint = ", ".join(f"**{k.title()}**" for k in list(food_categories.keys())[:3])
    return ("I'm here to help you order delicious food! 🍕\n\n"
            "You can:\n"
            "• Ask for **Menu** 📋\n"
            "• Ask for **Prices** 💰\n"
            f"• Ask for {category_hint if category_hint else 'any category'} 🍽️\n"
            "• Tell me a food name to order 🍔\n\n"
            "What would you like?")


def _category_response(category):
    items = food_categories[category]["items"]
    response = food_categories[category]["response"] + "\n\n"
    for item in items[:8]:
        emoji = get_food_emoji(item)
        response += f"  • {item} {emoji}\n"
    return response


def _respond_for_intent(intent):
    if intent == "tracking":
        return random.choice(responses["tracking"]) if foodbot.context['order_history'] else random.choice(responses["no_order"])
    if intent == "delivery_time":
        return random.choice(responses["delivery_time"]) if foodbot.context['order_history'] else random.choice(responses["no_order"])
    if intent == "cancel":
        return random.choice(responses["cancel"]) if foodbot.context['order_history'] else random.choice(responses["no_order"])
    if intent == "food":
        return random.choice(responses["order"])
    if intent == "confirm":
        # Reached only outside the awaiting-confirmation flow - treat as
        # "place order" using whatever is currently in the cart, but still
        # go through the same final review step as the explicit path.
        if foodbot.context['cart']:
            bill_preview = generate_bill(foodbot.context['cart'])
            foodbot.context['awaiting_order_review'] = True
            return (f"{bill_preview}\n\nAre you sure you want to place this order? "
                    f"Say 'yes' to confirm or 'no' to keep shopping.")
        return "Your cart is empty! 🛒 Tell me what you'd like to order first."
    if intent in responses:
        return random.choice(responses[intent])
    return random.choice(responses["default"])

# ====================================================
# FLASK ROUTES
# ====================================================
@app.route('/chat', methods=['POST'])
def chat():
    try:
        data = request.json
        user_message = (data.get('message') or '').strip()
        session_id = data.get('sessionId')

        if not user_message:
            return jsonify({'error': 'No message provided'}), 400

        foodbot.context = _get_session_context(session_id)
        response = chatbot_response(user_message)

        return jsonify({
            'response': response,
            'awaiting_confirmation': foodbot.context.get('awaiting_confirmation', False),
            'order_history': foodbot.context.get('order_history', [])
        })
    except Exception as e:
        print(f"[ERROR] Chat endpoint: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/generate', methods=['POST'])
def generate():
    """Called by the Spring Boot backend in place of the old Gemini request.
    Expects: {"sessionId": <id>, "message": "<latest user text>"}. Spring
    also sends the full "messages" history for compatibility, but this
    model keeps its own per-session cart/state, so only the newest message
    is actually used.
    Returns: {"reply": "<text>"}"""
    try:
        data = request.json or {}
        session_id = data.get('sessionId')

        user_message = (data.get('message') or '').strip()
        if not user_message:
            messages = data.get('messages') or []
            if messages:
                user_message = (messages[-1].get('content') or '').strip()

        if not user_message:
            return jsonify({'error': 'No message provided'}), 400

        foodbot.context = _get_session_context(session_id)
        reply = chatbot_response(user_message)

        return jsonify({'reply': reply})
    except Exception as e:
        print(f"[ERROR] Generate endpoint: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/title', methods=['POST'])
def title():
    """Heuristic replacement for Gemini's generateTitle(). This model has no
    free-text generation, so build a short title straight from the first
    message instead of calling any LLM."""
    try:
        data = request.json or {}
        message = (data.get('message') or '').strip()
        if not message:
            return jsonify({'title': 'New Chat'})

        words = re.sub(r'[^a-zA-Z0-9\s]', ' ', message).split()
        short = " ".join(words[:5]).strip() or message[:30]
        return jsonify({'title': short[:40].title() or 'New Chat'})
    except Exception as e:
        print(f"[ERROR] Title endpoint: {e}")
        return jsonify({'title': 'New Chat'})


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'healthy',
        'model_loaded': foodbot.is_trained,
        'accuracy': foodbot.training_accuracy,
        'active_sessions': len(_session_contexts)
    })


@app.route('/reset', methods=['POST'])
def reset():
    data = request.json or {}
    session_id = data.get('sessionId')
    with _session_lock:
        if session_id:
            _session_contexts[str(session_id)] = _new_context()
        else:
            _session_contexts.clear()
    return jsonify({'status': 'reset', 'message': 'Conversation reset!'})

# ====================================================
# START SERVER
# ====================================================
if __name__ == '__main__':
    print("=" * 60)
    print("FOODBOT - Food Ordering Assistant")
    print("=" * 60)
    print(f"Model Accuracy: {foodbot.training_accuracy:.2%}")
    print(f"Vocabulary Size: {len(foodbot.vocabulary) if foodbot.vocabulary else 0}")
    print("=" * 60)
    print("Server running at http://localhost:5000")
    print("=" * 60)

    app.run(debug=True, port=5000, host='0.0.0.0', threaded=True)