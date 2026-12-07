import os
import re
import uuid
import shutil
import json
import urllib.request
from urllib.parse import urlencode, quote
from datetime import date, datetime
import traceback
import time

import cv2
import pytesseract
from passlib.context import CryptContext
from pydantic import BaseModel, EmailStr
pwd_context = CryptContext(
    schemes=["bcrypt"],
    deprecated="auto"
)
class SignupRequest(BaseModel):
    name: str
    email: EmailStr
    password: str


class LoginRequest(BaseModel):
    email: EmailStr
    password: str

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException,
)
from fastapi.responses import FileResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from database import (
    initialize_database,
    add_expense,
    get_all_expenses,
    update_expense,
    save_budget,
    get_budget,
    get_connection,
    is_postgres,
    database_status,
    create_user,
    get_user_by_email,
)


# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Use the system Tesseract executable on Render/Linux, while keeping
# the existing Windows installation path for local development.
_tesseract_path = shutil.which("tesseract")
if _tesseract_path:
    pytesseract.pytesseract.tesseract_cmd = _tesseract_path
else:
    _windows_tesseract = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.path.isfile(_windows_tesseract):
        pytesseract.pytesseract.tesseract_cmd = _windows_tesseract

ALLOWED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
}

MAX_UPLOAD_SIZE = 10 * 1024 * 1024  # 10 MB

MIME_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".bmp": "image/bmp",
    ".webp": "image/webp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
}


SUPABASE_URL = os.getenv("SUPABASE_URL", "").rstrip("/")
SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")
STORAGE_BUCKET = "receipt-images"

def storage_is_enabled():
    return bool(SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY)

def _storage_request(filename, method="GET", content=None):
    safe_name = validate_receipt_filename(filename)
    url = (
        f"{SUPABASE_URL}/storage/v1/object/"
        f"{STORAGE_BUCKET}/{quote(safe_name)}"
    )
    headers = {
        "Authorization": f"Bearer {SUPABASE_SERVICE_ROLE_KEY}",
        "apikey": SUPABASE_SERVICE_ROLE_KEY,
    }
    if content is not None:
        extension = os.path.splitext(safe_name)[1].lower()
        headers["Content-Type"] = MIME_TYPES.get(extension, "application/octet-stream")
        headers["x-upsert"] = "true"
    request = urllib.request.Request(url, data=content, headers=headers, method=method)
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()

def upload_receipt_to_storage(filename, content):
    if storage_is_enabled():
        _storage_request(filename, method="POST", content=content)

def download_receipt_from_storage(filename):
    return _storage_request(filename, method="GET")

def delete_receipt_from_storage(filename):
    if storage_is_enabled():
        _storage_request(filename, method="DELETE")


app = FastAPI(
    title="ExpenseWise API",
    description=(
        "Automated Receipt Parsing and "
        "Predictive Personal Budgeting System"
    ),
    version="1.5.0",
)

@app.post("/signup")
def signup(user: SignupRequest):
    existing_user = get_user_by_email(user.email)

    if existing_user:
        raise HTTPException(
            status_code=400,
            detail="Email already registered"
        )

    password_hash = pwd_context.hash(user.password)

    created = create_user(
        user.name,
        user.email,
        password_hash
    )

    if not created:
        raise HTTPException(
            status_code=400,
            detail="Unable to create account"
        )

    return {"message": "Account created successfully"}


@app.post("/login")
def login(user: LoginRequest):
    existing_user = get_user_by_email(user.email)

    if not existing_user:
        raise HTTPException(
            status_code=401,
            detail="Invalid email or password"
        )

    if not pwd_context.verify(
        user.password,
        existing_user["password_hash"]
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid email or password"
        )

    return {
        "message": "Login successful",
        "user": {
            "id": existing_user["id"],
            "name": existing_user["name"],
            "email": existing_user["email"]
        }
    }

# =========================================================
# CORS CONFIGURATION
# =========================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
        "null",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================================================
# REQUEST MODELS
# =========================================================

class ExpenseCreate(BaseModel):
    merchant: str = Field(min_length=1, max_length=150)
    expense_date: date
    amount: float = Field(gt=0, le=100000000)
    category: str = Field(min_length=1, max_length=50)


class ReceiptConfirm(BaseModel):
    merchant: str = Field(min_length=1, max_length=150)
    expense_date: date
    amount: float = Field(gt=0, le=100000000)
    category: str = Field(min_length=1, max_length=50)
    receipt_filename: str = Field(min_length=1, max_length=255)


# =========================================================
# DATABASE INITIALIZATION
# =========================================================

@app.on_event("startup")
def startup_event():
    initialize_database()


# =========================================================
# DATE NORMALIZATION
# =========================================================


def normalize_date(value):
    """Convert supported receipt date formats to YYYY-MM-DD."""

    if not value:
        return None

    value = re.sub(r"\s+", " ", str(value).strip())

    formats = [
        "%Y-%m-%d",
        "%Y/%m/%d",

        # Indian date formats: DD/MM/YYYY
        "%d-%m-%Y",
        "%d/%m/%Y",
        "%d-%m-%y",
        "%d/%m/%y",

        # US date formats: MM/DD/YYYY
        "%m/%d/%Y",
        "%m-%d-%Y",
        "%m/%d/%y",
        "%m-%d-%y",

        # Month-name formats
        "%d %b %Y",
        "%d %B %Y",
        "%b %d %Y",
        "%B %d %Y",
        "%b %d, %Y",
        "%B %d, %Y",
    ]

    cleaned = value.replace(".", "")

    for fmt in formats:
        try:
            return datetime.strptime(
                cleaned, fmt
            ).date().isoformat()

        except ValueError:
            continue

    return None

# =========================================================
# PARSE STORED EXPENSE DATE
# =========================================================

def parse_stored_date(value):
    if not value:
        return None

    try:
        normalized = normalize_date(value)

        if not normalized:
            return None

        return datetime.strptime(
            normalized,
            "%Y-%m-%d"
        ).date()

    except (ValueError, TypeError):
        return None

# =========================================================
# SAVE UPLOADED RECEIPT
# =========================================================

async def save_uploaded_file(file: UploadFile):
    original_name = os.path.basename(
        file.filename or "receipt.jpg"
    )

    extension = os.path.splitext(original_name)[1].lower()

    if extension not in ALLOWED_EXTENSIONS:
        await file.close()
        raise HTTPException(
            status_code=400,
            detail=(
                "Unsupported file type. "
                "Upload a supported receipt image."
            ),
        )

    unique_name = f"{uuid.uuid4().hex}{extension}"
    file_path = os.path.join(UPLOAD_FOLDER, unique_name)

    try:
        content = await file.read(MAX_UPLOAD_SIZE + 1)

        if len(content) > MAX_UPLOAD_SIZE:
            raise HTTPException(
                status_code=413,
                detail="Receipt image must be 10 MB or smaller.",
            )

        if not content:
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is empty.",
            )

        with open(file_path, "wb") as buffer:
            buffer.write(content)

        # Keep the local file for OCR processing and also persist it in
        # private Supabase Storage when cloud credentials are configured.
        if storage_is_enabled():
            upload_receipt_to_storage(unique_name, content)

    except HTTPException:
        if os.path.isfile(file_path):
            os.remove(file_path)
        raise

    except Exception as error:
        if os.path.isfile(file_path):
            os.remove(file_path)
        raise HTTPException(
            status_code=500,
            detail=f"Unable to save receipt: {error}",
        )

    finally:
        await file.close()

    return file_path, original_name, unique_name



def preprocess_image(image_path):
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Unable to read the receipt image.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    height, width = gray.shape

    # Enlarge small receipt images
    if max(height, width) < 1500:
        scale = 1500 / max(height, width)

        gray = cv2.resize(
            gray,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC,
        )

    # Reduce image noise
    gray = cv2.GaussianBlur(
        gray,
        (3, 3),
        0,
    )

    # Improve text contrast
    processed = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11,
    )

    return processed


# =========================================================
# IMAGE PREPROCESSING
# =========================================================



def extract_ocr_text(image_path):
    """
    OCR extraction with timing diagnostics.
    Keeps both PSM 6 and PSM 11 detection modes.
    """

    total_start = time.perf_counter()

    # Step 1: Image preprocessing
    preprocess_start = time.perf_counter()
    processed_image = preprocess_image(image_path)
    preprocess_time = time.perf_counter() - preprocess_start

    # Step 2: First OCR attempt
    ocr_start = time.perf_counter()
    text_block = pytesseract.image_to_string(
        processed_image,
        config="--oem 3 --psm 6",
    )
    first_ocr_time = time.perf_counter() - ocr_start

        # Step 3: Use the first OCR result
    result = text_block.strip()

    # Step 4: Retry OCR only if the first result is too short
    readable_letters = len(
        re.findall(r"[A-Za-z]", result)
    )

    second_ocr_time = 0

    if readable_letters < 20:
        second_start = time.perf_counter()

        text_sparse = pytesseract.image_to_string(
            processed_image,
            config="--oem 3 --psm 11",
        )

        second_ocr_time = time.perf_counter() - second_start

        if len(text_sparse.strip()) > len(result):
            result = text_sparse.strip()

    # Step 5: Calculate OCR time
    total_time = time.perf_counter() - total_start

    print("\n===== OCR PERFORMANCE =====")
    print(f"Image preprocessing: {preprocess_time:.2f} seconds")
    print(f"First OCR (PSM 6): {first_ocr_time:.2f} seconds")
    print(f"Second OCR (PSM 11): {second_ocr_time:.2f} seconds")
    print(f"Total OCR time: {total_time:.2f} seconds")
    print("===========================\n")

    return result


# =========================================================
# MERCHANT DETECTION
# =========================================================

def find_merchant(text):
    if not text:
        return None

    lines = [
        re.sub(r"\s+", " ", line).strip()
        for line in text.splitlines()
        if line.strip()
    ]

    ignored_phrases = [
        "receipt", "invoice", "tax", "total", "subtotal",
        "amount", "date", "time", "terminal", "cashier",
        "ticket", "gst", "vat", "cash", "change",
        "bank card", "approval", "thank you", "thankyou",
        "address", "phone", "telephone", "customer",
        "description", "quantity", "price", "table",
        "pax", "billing", "shipping", "delivery",
"good food", "great prices"
    ]

    candidates = []

    for index, line in enumerate(lines[:10]):
        if re.search(r"\d", line):
            continue

        cleaned = re.sub(r"[^A-Za-z&'. -]", " ", line)
        cleaned = re.sub(
    r"^\s*ef(?=MarketFresh)",
    "",
    cleaned,
    flags=re.IGNORECASE
)

        for phrase in ignored_phrases:
            cleaned = re.sub(
                rf"\b{re.escape(phrase)}\b",
                " ",
                cleaned,
                flags=re.IGNORECASE
            )

        cleaned = re.sub(r"\s+", " ", cleaned).strip(" .'-")

        if len(cleaned) < 5:
            continue
            if len(re.findall(r"[A-Za-z]", cleaned)) < 5:
                continue

        # Reject repeated OCR characters and meaningless text
        words = cleaned.upper().split()

        if len(words) >= 3:
            unique_words = set(words)

            if len(unique_words) <= 2:
                continue

        if re.search(r"(.)\1{2,}", cleaned):
            continue

        if len(re.findall(r"[AEIOU]", cleaned.upper())) / len(cleaned) < 0.20:
            continue

        score = len(cleaned) - (index * 2)

        if index <= 3:
            score += 10

        candidates.append((score, cleaned))

    print("MERCHANT CANDIDATES:", candidates)

    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]

        

# =========================================================
# DATE DETECTION
# =========================================================


def find_date(text):
    """Find and interpret receipt dates."""

    if not text:
        return None

    content = text or ""

    # Identify likely US receipts.
    is_us_receipt = (
        bool(re.search(r"\$\s*\d", content))
        and bool(re.search(r"\b[A-Z]{2}\s+\d{5}\b", content))
    )

    patterns = [
        r"\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b",
        r"\b\d{1,2}[/-]\d{1,2}[/-]\d{4}\b",
        r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2}\b",
        (
            r"\b\d{1,2}\s+"
            r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
            r"[a-z]*\.?,?\s+\d{4}\b"
        ),
        (
            r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
            r"[a-z]*\.?\s+\d{1,2},?\s+\d{4}\b"
        ),
    ]

    for pattern in patterns:
        match = re.search(pattern, content, re.IGNORECASE)

        if match:
            date_value = match.group(0).strip()

            numeric_match = re.fullmatch(
                r"(\d{1,2})[/-](\d{1,2})[/-](\d{4})",
                date_value
            )

            if numeric_match and is_us_receipt:
                month, day, year = numeric_match.groups()

                try:
                    return datetime(
                        int(year),
                        int(month),
                        int(day)
                    ).date().isoformat()
                except ValueError:
                    continue

            return date_value

    return None



# =========================================================
# AMOUNT DETECTION
# =========================================================

def find_amounts(text):
    pattern = (
        r"(?<![\d.])"
        r"(?:\d{1,3}(?:,\d{3})+|\d+)"
        r"\.\d{2}(?!\d)"
    )

    amounts = []

    for number in re.findall(pattern, text or ""):
        try:
            value = float(number.replace(",", ""))

            if 0 <= value <= 1000000 and number not in amounts:
                amounts.append(number)

        except ValueError:
            continue

    return amounts


# =========================================================
# TOTAL AMOUNT DETECTION
# =========================================================


def find_total(text):
    if not text:
        return None

    amount_pattern = (
        r"(?<![\d./])"
        r"(?:₹|\$|Rs\.?|INR)?\s*"
        r"((?:\d{1,3}(?:,\d{3})+|\d+)"
        r"(?:\.\d{1,2})?)"
        r"(?!\d)"
    )

    lines = [
        re.sub(r"\s+", " ", line).strip()
        for line in text.splitlines()
        if line.strip()
    ]

    print("===== RECEIPT TOTAL DEBUG =====")

    priority_keywords = [
        r"\bgrand\s+total\b",
        r"\btotal\s+amount\b",
        r"\bnet\s+payable\b",
        r"\bamount\s+payable\b",
        r"\btotal\s+payable\b",
        r"\btotal\s+due\b",
        r"\btotal\b",
    ]

    excluded_keywords = [
        r"\bsub\s*[- ]?total\b",
        r"\bdiscount\b",
        r"\btax\b",
        r"\bchange\b",
    ]

    for keyword in priority_keywords:
        for index, line in enumerate(lines):

            # Ignore item-table headings
            if re.search(
                r"\b(item|price|qty|quantity)\b",
                line,
                re.IGNORECASE,
            ):
                continue

            label = re.search(
                keyword,
                line,
                re.IGNORECASE,
            )

            if not label:
                continue

            if any(
                re.search(pattern, line, re.IGNORECASE)
                for pattern in excluded_keywords
            ):
                continue

            print("TOTAL CANDIDATE LINE:", repr(line))

            # Only search for an amount AFTER the total label
            text_after_label = line[label.end():]

            matches = list(
                re.finditer(
                    amount_pattern,
                    text_after_label,
                    re.IGNORECASE,
                )
            )

            # If the amount is on the next line, check that line
            if not matches and index + 1 < len(lines):
                next_line = lines[index + 1]

                matches = list(
                    re.finditer(
                        amount_pattern,
                        next_line,
                        re.IGNORECASE,
                    )
                )

                if matches:
                    print("CHECKING NEXT LINE:", repr(next_line))

            print("MATCH COUNT:", len(matches))

            for match in matches:
                value = match.group(1)

                try:
                    numeric_value = float(
                        value.replace(",", "")
                    )

                    if 0 < numeric_value <= 100000000:
                        print("DETECTED FINAL TOTAL:", value)
                        print("==============================")
                        return value.replace(",", "")

                except ValueError:
                    continue

    print("No reliable final total found.")
    print("==============================")

    return None




# =========================================================
# AUTOMATIC EXPENSE CATEGORIZATION
# =========================================================


def categorize_expense(merchant, text):
    content = f"{merchant or ''} {text or ''}".lower()

    # Normalize text
    content = re.sub(r"[^a-z0-9\s]", " ", content)
    content = re.sub(r"\s+", " ", content).strip()

    category_keywords = {
        "Food": [
            "restaurant", "cafe", "coffee", "pizza",
            "burger", "sushi", "food", "bakery",
            "lunch", "dinner", "dining", "swiggy",
            "zomato", "dominos", "kfc", "mcdonalds",
            "foodie bites", "hotel", "dhaba"
        ],

        "Groceries": [
            "grocery", "supermarket", "vegetables",
            "fruits", "milk", "provision store",
            "rice", "wheat", "flour", "fresh mart",
            "marketfresh", "departmental store"
        ],

        "Transportation": [
            "petrol", "fuel", "gas station", "taxi",
            "uber", "ola", "bus", "train", "parking",
            "metro", "transport", "rapido", "diesel"
        ],

        "Healthcare": [
            "pharmacy", "medical store", "hospital",
            "clinic", "medicine", "healthcare",
            "doctor", "diagnostic", "laboratory"
        ],

        "Shopping": [
            "shopping", "clothing", "amazon",
            "fashion", "retail", "mall", "t shirt",
            "pants", "trousers", "jeans", "shoes",
            "footwear", "dress", "jacket", "garment",
            "watches", "appliances", "electronics"
        ],

        "Utilities": [
            "electricity", "water bill", "internet",
            "broadband", "mobile recharge", "utility",
            "bescom", "gas bill", "telephone bill"
        ],

        "Entertainment": [
            "cinema", "movie", "theatre", "netflix",
            "concert", "entertainment", "spotify",
            "game", "gaming", "subscription"
        ],

        "Education": [
            "school", "college", "university",
            "tuition", "course", "books", "stationery",
            "education", "exam fee"
        ],

        "Personal Care": [
            "salon", "haircut", "beauty",
            "cosmetics", "spa", "personal care"
        ],

        "Housing": [
            "rent", "maintenance", "apartment",
            "house rent", "property"
        ]
    }
        # Match category keywords
    for category, keywords in category_keywords.items():
        if any(keyword in content for keyword in keywords):
            print(f"Detected Merchant: {merchant}", flush=True)
            print(f"Detected Category: {category}", flush=True)
            return category

    print(f"Detected Merchant: {merchant}", flush=True)
    print("Detected Category: Other", flush=True)
    return "Other"




# =========================================================
# VALIDATE RECEIPT FILENAME
# =========================================================

def validate_receipt_filename(filename):
    """
    Only allow a filename that points to a file inside
    the uploads directory.
    """

    safe_filename = os.path.basename(filename or "")

    if not safe_filename or safe_filename != filename:
        raise HTTPException(
            status_code=400,
            detail="Invalid receipt filename.",
        )

    extension = os.path.splitext(safe_filename)[1].lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported receipt image type.",
        )

    file_path = os.path.realpath(
        os.path.join(UPLOAD_FOLDER, safe_filename)
    )

    uploads_root = os.path.realpath(UPLOAD_FOLDER)

    if os.path.commonpath(
        [uploads_root, file_path]
    ) != uploads_root:
        raise HTTPException(
            status_code=400,
            detail="Invalid receipt path.",
        )

    if not os.path.isfile(file_path) and not storage_is_enabled():
        raise HTTPException(
            status_code=404,
            detail="Receipt image not found. Please upload it again.",
        )

    return safe_filename


# =========================================================
# HOME
# =========================================================
@app.get("/database-status")
def check_database_status():
    return database_status()
@app.get("/")
def home():
    return {
        "message": "Welcome to ExpenseWise API!",
        "status": "running",
    }


# =========================================================
# ADD EXPENSE MANUALLY
# =========================================================

@app.post("/expenses", status_code=201)
def create_expense(expense: ExpenseCreate):
    merchant = expense.merchant.strip()
    category = expense.category.strip()

    if not merchant:
        raise HTTPException(
            status_code=422,
            detail="Merchant or description cannot be empty.",
        )

    if not category:
        raise HTTPException(
            status_code=422,
            detail="Category cannot be empty.",
        )

    try:
        amount = round(expense.amount, 2)

        expense_id = add_expense(
            merchant=merchant,
            expense_date=expense.expense_date.isoformat(),
            amount=amount,
            category=category,
            receipt_filename=None,
        )

        return {
            "message": "Expense added successfully.",
            "expense_id": expense_id,
            "merchant": merchant,
            "expense_date": expense.expense_date.isoformat(),
            "amount": amount,
            "category": category,
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to save expense: {error}",
        )


# =========================================================
# UPLOAD RECEIPT
# =========================================================

@app.post("/upload-receipt")
async def upload_receipt(file: UploadFile = File(...)):
    _, original_name, stored_filename = (
        await save_uploaded_file(file)
    )

    return {
        "filename": original_name,
        "receipt_filename": stored_filename,
        "message": "Receipt uploaded and saved successfully.",
    }


# =========================================================
# EXTRACT TEXT
# =========================================================

@app.post("/extract-text")
async def extract_text(file: UploadFile = File(...)):
    file_path, original_name, _ = await save_uploaded_file(file)

    try:
        extracted_text = extract_ocr_text(file_path)
        print("===== RAW OCR TEXT =====")
        print(extracted_text)
        print("========================")

        merchant = find_merchant(extracted_text)
        detected_date = find_date(extracted_text)
        expense_date = normalize_date(detected_date)

        return {
            "filename": original_name,
            "extracted_text": extracted_text,
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"OCR processing failed: {error}",
        )


# =========================================================
# RECEIPT CURRENCY DETECTION AND CONVERSION
# =========================================================



def detect_receipt_currency(text):
    """Detect the currency printed on a receipt."""

    content = text or ""

    # Indian currency markers
    if re.search(
        r"₹|\bINR\b|\bRs\.?\b|\bRupees?\b",
        content,
        re.IGNORECASE,
    ):
        return "INR"

    # US dollar markers
    if re.search(
        r"\bUSD\b|US\s+DOLLARS?|\$",
        content,
        re.IGNORECASE,
    ):
        return "USD"

    # Default currency when no marker is present
    return "INR"
print("INR test:", detect_receipt_currency("Total ₹500"))
print("USD test:", detect_receipt_currency("Total $25"))
print("Rs test:", detect_receipt_currency("Total Rs. 500"))
print("Default test:", detect_receipt_currency("Total 500"))

# =========================================================
# USD TO INR EXCHANGE RATE
# =========================================================


def get_usd_to_inr_rate(receipt_date=None):
    """
    Fetch USD-to-INR exchange rate.

    Checks the receipt date and up to 7 previous days.
    Uses the latest rate if the receipt date is missing.
    """

    import json
    import urllib.request
    import time
    from datetime import date, timedelta

    # Maximum time allowed for the complete lookup
    deadline = time.monotonic() + 12

    providers = [
        {
            "name": "Currency API",
            "urls": [],
            "rate_path": ["usd", "inr"],
        },
        {
            "name": "Frankfurter",
            "urls": [],
            "rate_path": ["rates", "INR"],
        },
    ]

    if not receipt_date:
        print("Receipt date not detected. Trying latest exchange rate.")
        lookup_dates = [None]

    else:
        try:
            target_date = date.fromisoformat(receipt_date)
        except ValueError:
            raise ValueError(
                "Invalid receipt date. Please check the date."
            )

        lookup_dates = [
            target_date - timedelta(days=days_back)
            for days_back in range(8)
        ]

    for lookup_date in lookup_dates:

        if lookup_date is None:
            date_text = "latest"

            providers[0]["urls"] = [
                "https://cdn.jsdelivr.net/npm/@fawazahmed0/currency-api@latest/v1/currencies/usd.json",
                "https://latest.currency-api.pages.dev/v1/currencies/usd.json",
            ]

            providers[1]["urls"] = [
                "https://api.frankfurter.dev/v1/latest?base=USD&symbols=INR"
            ]

        else:
            date_text = lookup_date.isoformat()

            providers[0]["urls"] = [
                (
                    "https://cdn.jsdelivr.net/npm/"
                    f"@fawazahmed0/currency-api@{date_text}/"
                    "v1/currencies/usd.json"
                ),
                (
                    f"https://{date_text}.currency-api.pages.dev/"
                    "v1/currencies/usd.json"
                ),
            ]

            providers[1]["urls"] = [
                (
                    f"https://api.frankfurter.dev/v1/"
                    f"{date_text}?base=USD&symbols=INR"
                )
            ]

        for provider in providers:

            for url in provider["urls"]:

                remaining_time = deadline - time.monotonic()

                if remaining_time <= 0:
                    break

                try:
                    request = urllib.request.Request(
                        url,
                        headers={
                            "User-Agent": "ExpenseWise/2.0",
                            "Accept": "application/json",
                        },
                    )

                    with urllib.request.urlopen(
                        request,
                        timeout=min(3, remaining_time),
                    ) as response:

                        payload = json.loads(
                            response.read().decode("utf-8")
                        )

                    rate = payload

                    for key in provider["rate_path"]:
                        rate = rate[key]

                    exchange_rate = float(rate)

                    if not (0 < exchange_rate < 100000):
                        raise ValueError("Invalid exchange rate.")

                    exchange_rate_date = str(
                        payload.get(
                            "date",
                            date.today().isoformat()
                            if date_text == "latest"
                            else date_text
                        )
                    )

                    print(f"Exchange rate provider: {provider['name']}")
                    print(f"USD to INR rate: {exchange_rate}")
                    print(f"Rate date: {exchange_rate_date}")

                    if not receipt_date:
                        print(
                            "NOTICE: Receipt date not detected. "
                            "Latest exchange rate used."
                        )

                    return exchange_rate, exchange_rate_date

                except Exception as error:
                    print(
                        f"{provider['name']} failed for "
                        f"{date_text}: {error}"
                    )

            if time.monotonic() >= deadline:
                break

        if time.monotonic() >= deadline:
            break

    raise ValueError(
        "Unable to retrieve the USD-to-INR exchange rate. "
        "Please check your internet connection and try again."
    )

# =========================================================
# PREVIEW RECEIPT — DOES NOT SAVE AN EXPENSE
# =========================================================


@app.post("/preview-receipt")
async def preview_receipt(file: UploadFile = File(...)):
    file_path = None

    try:
        file_path, original_name, stored_filename = (
            await save_uploaded_file(file)
        )

        # Extract receipt text
        extracted_text = extract_ocr_text(file_path)
        print("===== RAW OCR TEXT =====")
        print(extracted_text)
        print("========================")

        # Detect receipt information
        merchant = find_merchant(extracted_text)
        detected_date = find_date(extracted_text)
        expense_date = normalize_date(detected_date)

        amounts = find_amounts(extracted_text)
        total_amount = find_total(extracted_text)

        category = categorize_expense(
            merchant,
            extracted_text,
        )

        # Normalize date
        if expense_date:
            try:
                expense_date = date.fromisoformat(
                    expense_date
                ).isoformat()
            except ValueError:
                expense_date = ""

        # Initialize amount and currency information
        numeric_amount = None
        original_amount = None

        currency = detect_receipt_currency(
            extracted_text
        )

        exchange_rate = None
        exchange_rate_date = ""

        conversion_message = (
            "Amount treated as Indian rupees (INR)."
        )

        # Process receipt total
        if total_amount:
            try:
                candidate = float(
                    total_amount.replace(",", "")
                )

                if 0 < candidate <= 100000000:

                    original_amount = round(
                        candidate,
                        2,
                    )

                    numeric_amount = original_amount

                    # USD TO INR CONVERSION
                    if currency == "USD":

                        exchange_rate, exchange_rate_date = (
                            get_usd_to_inr_rate(expense_date)
                        )

                        numeric_amount = round(
                            original_amount * exchange_rate,
                            2,
                        )

                        conversion_message = (
                            f"Converted ${original_amount:,.2f} USD to "
                            f"₹{numeric_amount:,.2f} INR using an exchange "
                            f"rate of 1 USD = ₹{exchange_rate:,.4f}"
                        )

                        if exchange_rate_date:

                            conversion_message += (
                                f" (rate date: {exchange_rate_date})."
                            )

                        else:

                            conversion_message += "."

                    # INR RECEIPT
                    else:

                        conversion_message = (
                            f"Detected amount: "
                            f"₹{numeric_amount:,.2f} INR."
                        )

            except (ValueError, TypeError) as error:

                numeric_amount = None

                if currency == "USD":

                    raise HTTPException(
                        status_code=503,
                        detail=(
                            "Could not convert USD to INR. "
                            "Check your internet connection "
                            "and scan again. "
                            f"({error})"
                        ),
                    )

        # Return receipt preview
        return {
            "message": (
                "Receipt processed. "
                "Review details before saving."
            ),

            "filename": original_name,

            "receipt_filename": stored_filename,

            "merchant": merchant or "",

            "date": expense_date or "",

            "total_amount": numeric_amount,

            "original_total_amount": original_amount,

            "detected_currency": currency,

            "converted_currency": "INR",

            "exchange_rate": exchange_rate,

            "exchange_rate_date": exchange_rate_date,

            "conversion_message": conversion_message,

            "detected_amounts": amounts,

            "category": category or "Other",

            "raw_text": extracted_text,

            "saved_to_database": False,
        }

    except HTTPException:
        raise

    except Exception as error:

        traceback.print_exc()

    
    except HTTPException:
        raise

    except Exception as exc:

        traceback.print_exc()

        if file_path and os.path.isfile(file_path):

            try:
                os.remove(file_path)

            except OSError:
                pass

        raise HTTPException(
            status_code=500,
            detail=f"Receipt preview failed: {str(exc)}",
        )

    


# =========================================================
# CONFIRM RECEIPT — SAVE REVIEWED EXPENSE
# =========================================================

@app.post("/confirm-receipt", status_code=201)
def confirm_receipt(expense: ReceiptConfirm):
    merchant = expense.merchant.strip()
    category = expense.category.strip()

    if not merchant:
        raise HTTPException(
            status_code=422,
            detail="Please enter a merchant name.",
        )

    if not category:
        raise HTTPException(
            status_code=422,
            detail="Please select a category.",
        )

    receipt_filename = validate_receipt_filename(
        expense.receipt_filename
    )

    try:
        amount = round(expense.amount, 2)

        expense_id = add_expense(
            merchant=merchant,
            expense_date=expense.expense_date.isoformat(),
            amount=amount,
            category=category,
            receipt_filename=receipt_filename,
        )

        return {
            "message": "Receipt expense saved successfully.",
            "expense_id": expense_id,
            "merchant": merchant,
            "expense_date": expense.expense_date.isoformat(),
            "amount": amount,
            "category": category,
            "receipt_filename": receipt_filename,
            "saved_to_database": True,
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to save receipt expense: {error}",
        )



# =========================================================
# SMART DUPLICATE RECEIPT DETECTOR
# =========================================================
@app.post("/check-duplicate")
def check_duplicate_receipt(expense: ReceiptConfirm):

    merchant = expense.merchant.strip().lower()
    expense_date = expense.expense_date.isoformat()
    amount = round(expense.amount, 2)

    connection = None

    try:
        connection = get_connection()
        cursor = connection.cursor()

        cursor.execute("""
    SELECT id, merchant, expense_date, amount, category
    FROM expenses
    WHERE LOWER(TRIM(merchant)) = LOWER(TRIM(?))
      AND expense_date = ?
      AND ROUND(CAST(amount AS NUMERIC), 2) = ?
""", (merchant, expense_date, amount))

        matches = [dict(row) for row in cursor.fetchall()]

        return {
            "possible_duplicate": len(matches) > 0,
            "matches": matches,
            "message": (
                "A possible duplicate receipt was found."
                if matches
                else "No duplicate receipt found."
            )
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Duplicate checking failed: {error}"
        )

    finally:
        if connection is not None:
            connection.close()







# =========================================================
# LEGACY PARSE RECEIPT — STILL AUTO-SAVES WHEN DETAILS EXIST
# =========================================================

@app.post("/parse-receipt")
async def parse_receipt(file: UploadFile = File(...)):
    file_path, original_name, stored_filename = (
        await save_uploaded_file(file)
    )

    try:
        extracted_text = extract_ocr_text(file_path)

        merchant = find_merchant(extracted_text)
        detected_date = find_date(extracted_text)
        expense_date = normalize_date(detected_date)

        amounts = find_amounts(extracted_text)
        total_amount = find_total(extracted_text)

        category = categorize_expense(
            merchant,
            extracted_text,
        )

        expense_id = None
        saved_to_database = False

        if total_amount is not None and expense_date:
            try:
                numeric_amount = float(
                    total_amount.replace(",", "")
                )

                if 0 < numeric_amount <= 1000000:
                    try:
                        parsed_date = date.fromisoformat(
                            expense_date
                        )
                    except ValueError:
                        parsed_date = None

                    if parsed_date is not None:
                        expense_id = add_expense(
                            merchant=merchant or "Unknown Merchant",


                            category=category,
                            receipt_filename=stored_filename,
                        )

                        saved_to_database = True

            except (ValueError, TypeError):
                pass

        return {
            "filename": original_name,
            "receipt_filename": stored_filename,
            "merchant": merchant,
            "date": expense_date,
            "total_amount": total_amount,
            "detected_amounts": amounts,
            "category": category,
            "expense_id": expense_id,
            "saved_to_database": saved_to_database,
            "raw_text": extracted_text,
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Receipt parsing failed: {error}",
        )


# =========================================================
# GET ALL EXPENSES
# =========================================================

@app.get("/expenses")
def get_expenses():
    try:
        expenses = get_all_expenses()

        return {
            "count": len(expenses),
            "expenses": expenses,
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to retrieve expenses: {error}",
        )


# =========================================================
# EDIT EXPENSE
# =========================================================

@app.put("/expenses/{expense_id}")
def edit_expense(expense_id: int, expense: ExpenseCreate):
    """Update the editable details of an existing expense."""

    merchant = expense.merchant.strip()
    category = expense.category.strip()

    if not merchant:
        raise HTTPException(
            status_code=422,
            detail="Merchant or description cannot be empty.",
        )

    if not category:
        raise HTTPException(
            status_code=422,
            detail="Category cannot be empty.",
        )

    try:
        amount = round(expense.amount, 2)

        updated = update_expense(
            expense_id=expense_id,
            merchant=merchant,
            expense_date=expense.expense_date.isoformat(),
            amount=amount,
            category=category,
        )

        if not updated:
            raise HTTPException(
                status_code=404,
                detail=f"Expense with ID {expense_id} was not found.",
            )

        return {
            "message": "Expense updated successfully.",
            "expense_id": expense_id,
            "merchant": merchant,
            "expense_date": expense.expense_date.isoformat(),
            "amount": amount,
            "category": category,
        }

    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to update expense: {error}",
        )


# =========================================================
# VIEW SAVED RECEIPT IMAGE
# =========================================================

@app.get("/expenses/{expense_id}/receipt")
def view_saved_receipt(expense_id: int):
    """
    Return the receipt image associated with an expense.

    The image is served only if the expense exists, the
    database has a receipt filename, and that file exists
    inside the uploads directory.
    """

    connection = None

    try:
        connection = get_connection()
        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT id, receipt_filename
            FROM expenses
            WHERE id = ?
            """,
            (expense_id,),
        )

        expense = cursor.fetchone()

        if expense is None:
            raise HTTPException(
                status_code=404,
                detail=f"Expense with ID {expense_id} was not found.",
            )

        receipt_filename = expense["receipt_filename"]

        if not receipt_filename:
            raise HTTPException(
                status_code=404,
                detail="This expense does not have an attached receipt.",
            )

        safe_filename = validate_receipt_filename(
            receipt_filename
        )

        extension = os.path.splitext(safe_filename)[1].lower()
        media_type = MIME_TYPES.get(
            extension,
            "application/octet-stream",
        )

        if storage_is_enabled():
            image_bytes = download_receipt_from_storage(safe_filename)
            return Response(
                content=image_bytes,
                media_type=media_type,
                headers={"Content-Disposition": f'inline; filename="{safe_filename}"'},
            )

        image_path = os.path.realpath(
            os.path.join(UPLOAD_FOLDER, safe_filename)
        )
        return FileResponse(
            path=image_path,
            media_type=media_type,
            filename=safe_filename,
            content_disposition_type="inline",
        )

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to open saved receipt: {error}",
        )

    finally:
        if connection is not None:
            connection.close()


# =========================================================
# DELETE EXPENSE AND RECEIPT IMAGE
# =========================================================

@app.delete("/expenses/{expense_id}")
def delete_expense(expense_id: int):
    connection = None

    try:
        connection = get_connection()
        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT id, receipt_filename
            FROM expenses
            WHERE id = ?
            """,
            (expense_id,),
        )

        expense = cursor.fetchone()

        if expense is None:
            raise HTTPException(
                status_code=404,
                detail=f"Expense with ID {expense_id} was not found.",
            )

        receipt_filename = expense["receipt_filename"]

        cursor.execute(
            "DELETE FROM expenses WHERE id = ?",
            (expense_id,),
        )

        connection.commit()

        image_deleted = False

        if receipt_filename:
            try:
                safe_filename = validate_receipt_filename(
                    receipt_filename
                )
                if storage_is_enabled():
                    delete_receipt_from_storage(safe_filename)
                    image_deleted = True
                else:
                    image_path = os.path.join(
                        UPLOAD_FOLDER,
                        safe_filename,
                    )

                    if os.path.isfile(image_path):
                        os.remove(image_path)
                        image_deleted = True

            except HTTPException as error:
                # The database entry has already been deleted.
                # A missing receipt file is not a deletion failure.
                if error.status_code != 404:
                    raise

            except OSError as error:
                raise HTTPException(
                    status_code=500,
                    detail=(
                        "Expense was deleted, but receipt image "
                        f"could not be deleted: {error}"
                    ),
                )

        return {
            "message": "Expense deleted successfully.",
            "expense_id": expense_id,
            "expense_deleted": True,
            "receipt_image_deleted": image_deleted,
        }

    except HTTPException:
        raise

    except Exception as error:
        if connection is not None:
            connection.rollback()

        raise HTTPException(
            status_code=500,
            detail=f"Unable to delete expense: {error}",
        )

    finally:
        if connection is not None:
            connection.close()


# =========================================================
# EXPENSE SUMMARY
# =========================================================

@app.get("/expenses/summary")
def expenses_summary():
    connection = None

    try:
        connection = get_connection()
        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT
                COUNT(*) AS total_expenses,
                COALESCE(SUM(amount), 0) AS total_amount
            FROM expenses
            """
        )

        result = cursor.fetchone()

        return {
            "total_expenses": result["total_expenses"],
            "total_amount": round(
                float(result["total_amount"]),
                2,
            ),
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to retrieve expense summary: {error}",
        )

    finally:
        if connection is not None:
            connection.close()


# =========================================================
# MONTHLY EXPENSES
# =========================================================

@app.get("/expenses/monthly")
def monthly_expenses(year: int = None, month: int = None):
    today = date.today()

    selected_year = year if year is not None else today.year
    selected_month = month if month is not None else today.month

    if not 1 <= selected_month <= 12:
        raise HTTPException(
            status_code=400,
            detail="Month must be between 1 and 12.",
        )

    if not 1 <= selected_year <= 9999:
        raise HTTPException(
            status_code=400,
            detail="Invalid year.",
        )

    connection = None

    try:
        connection = get_connection()
        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT expense_date, amount, category
            FROM expenses
            WHERE expense_date IS NOT NULL
            """
        )

        expense_count = 0
        total_amount = 0.0
        category_totals = {}

        for row in cursor.fetchall():
            parsed_date = parse_stored_date(
                row["expense_date"]
            )

            if parsed_date is None:
                continue

            if (
                parsed_date.year != selected_year
                or parsed_date.month != selected_month
            ):
                continue

            amount = float(row["amount"] or 0)
            category = row["category"] or "Uncategorized"

            expense_count += 1
            total_amount += amount

            if category not in category_totals:
                category_totals[category] = {
                    "expense_count": 0,
                    "total_amount": 0.0,
                }

            category_totals[category]["expense_count"] += 1
            category_totals[category]["total_amount"] += amount

        category_breakdown = []

        for category, values in sorted(
            category_totals.items(),
            key=lambda item: item[1]["total_amount"],
            reverse=True,
        ):
            category_breakdown.append(
                {
                    "category": category,
                    "expense_count": values["expense_count"],
                    "total_amount": round(
                        values["total_amount"],
                        2,
                    ),
                }
            )

        return {
            "year": selected_year,
            "month": selected_month,
            "expense_count": expense_count,
            "total_amount": round(total_amount, 2),
            "category_breakdown": category_breakdown,
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to retrieve monthly expenses: {error}",
        )

    finally:
        if connection is not None:
            connection.close()


# =========================================================
# CATEGORY SUMMARY
# =========================================================

@app.get("/expenses/category-summary")
def expense_category_summary():
    connection = None

    try:
        connection = get_connection()
        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT
                COALESCE(category, 'Uncategorized') AS category,
                COUNT(*) AS expense_count,
                COALESCE(SUM(amount), 0) AS total_amount
            FROM expenses
            GROUP BY COALESCE(category, 'Uncategorized')
            ORDER BY total_amount DESC
            """
        )

        rows = cursor.fetchall()

        return {
            "categories": [
                {
                    "category": row["category"],
                    "expense_count": row["expense_count"],
                    "total_amount": round(
                        float(row["total_amount"]),
                        2,
                    ),
                }
                for row in rows
            ]
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to retrieve category summary: {error}",
        )

    finally:
        if connection is not None:
            connection.close()


# =========================================================
# MONTHLY HISTORY
# =========================================================

@app.get("/expenses/monthly-history")
def monthly_expense_history():
    connection = None

    try:
        connection = get_connection()
        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT expense_date, amount
            FROM expenses
            WHERE expense_date IS NOT NULL
            """
        )

        monthly_totals = {}

        for row in cursor.fetchall():
            parsed_date = parse_stored_date(
                row["expense_date"]
            )

            if parsed_date is None:
                continue

            month_key = parsed_date.strftime("%Y-%m")

            if month_key not in monthly_totals:
                monthly_totals[month_key] = {
                    "expense_count": 0,
                    "total_amount": 0.0,
                }

            monthly_totals[month_key]["expense_count"] += 1
            monthly_totals[month_key]["total_amount"] += float(
                row["amount"] or 0
            )

        history = []

        for month_key, values in sorted(
            monthly_totals.items(),
            reverse=True,
        ):
            history.append(
                {
                    "month": month_key,
                    "expense_count": values["expense_count"],
                    "total_amount": round(
                        values["total_amount"],
                        2,
                    ),
                }
            )

        return {
            "monthly_history": history
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to retrieve monthly history: {error}",
        )

    finally:
        if connection is not None:
            connection.close()


from datetime import datetime
from pydantic import BaseModel, Field


class BudgetCreate(BaseModel):
    month: str = Field(pattern=r"^\d{4}-(0[1-9]|1[0-2])$")
    amount: float = Field(gt=0, le=100000000)


@app.post("/budgets")
def create_or_update_budget(budget: BudgetCreate):
    return save_budget(budget.month, budget.amount)




   
@app.get("/budgets/{month}")
def read_budget(month: str):
    if not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", month):
        raise HTTPException(
            status_code=400,
            detail="Month must be in YYYY-MM format."
        )

    budget = get_budget(month)

    if budget is None:
        return {
            "month": month,
            "amount": 0
        }

    return budget
# =========================================================
# MONTHLY SPENDING NOTIFICATIONS
# =========================================================

@app.get("/notifications/monthly")
def monthly_spending_notifications():

    connection = None

    try:
        today = date.today()
        current_month = today.strftime("%Y-%m")

        connection = get_connection()
        cursor = connection.cursor()

        cursor.execute("""
            SELECT expense_date, amount
            FROM expenses
            WHERE expense_date IS NOT NULL
        """)

        monthly_spending = 0.0

        for row in cursor.fetchall():
            parsed_date = parse_stored_date(row["expense_date"])

            if parsed_date is None:
                continue

            if parsed_date.strftime("%Y-%m") == current_month:
                monthly_spending += float(row["amount"] or 0)

        monthly_spending = round(monthly_spending, 2)

        budget = get_budget(current_month)
        budget_amount = float(budget.get("amount", 0)) if budget else 0.0

        notifications = []

        if monthly_spending >= 10000:
            notifications.append({
                "type": "spending_alert",
                "title": "Monthly Spending Alert",
                "message": (
                    f"You have spent ₹{monthly_spending:,.2f} this month."
                )
            })

        if budget_amount > 0 and monthly_spending >= budget_amount * 0.92:
            notifications.append({
                "type": "budget_warning",
                "title": "Budget Limit Warning",
                "message": "You have used at least 92% of your monthly budget."
            })

        return {
            "month": current_month,
            "monthly_spending": monthly_spending,
            "budget_amount": budget_amount,
            "notifications": notifications
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to retrieve notifications: {error}"
        )

    finally:
        if connection is not None:
            connection.close()


# =========================================================
# MONTHLY EXPENSE PREDICTION
# =========================================================


@app.get("/expenses/prediction")
def predict_monthly_expenses():

    connection = None

    try:
        connection = get_connection()
        cursor = connection.cursor()

        cursor.execute("""
            SELECT expense_date, amount
            FROM expenses
            WHERE expense_date IS NOT NULL
        """)

        monthly_totals = {}

        for row in cursor.fetchall():

            parsed_date = parse_stored_date(row["expense_date"])

            if parsed_date is None:
                continue

            month_key = parsed_date.strftime("%Y-%m")

            monthly_totals[month_key] = (
                monthly_totals.get(month_key, 0.0)
                + float(row["amount"] or 0)
            )

        # Keep only the latest six months containing expenses.
        sorted_months = sorted(monthly_totals.keys())
        latest_months = sorted_months[-6:]

        if len(latest_months) < 3:
            return {
                "prediction_available": False,
                "months_with_data": len(latest_months),
                "message": (
                    "At least three different months of "
                    "expense history are required for prediction."
                )
            }

        # Get historical spending amounts.
        values = [
            monthly_totals[month]
            for month in latest_months
        ]

        # Linear Regression using the available monthly records.
        n = len(values)

        x_mean = (n - 1) / 2
        y_mean = sum(values) / n

        numerator = sum(
            (i - x_mean) * (value - y_mean)
            for i, value in enumerate(values)
        )

        denominator = sum(
            (i - x_mean) ** 2
            for i in range(n)
        )

        slope = numerator / denominator if denominator else 0

        prediction = max(
            0,
            y_mean + slope * n
        )

        # Upcoming calendar month.
        today = date.today()

        next_year = today.year
        next_month = today.month + 1

        if next_month > 12:
            next_month = 1
            next_year += 1

        forecast_month = f"{next_year:04d}-{next_month:02d}"

        return {
            "prediction_available": True,
            "forecast_month": forecast_month,
            "predicted_amount": round(prediction, 2),
            "currency": "INR",
            "months_analysed": n,
            "method": "Linear Regression",
            "historical_monthly_totals": [
                {
                    "month": month,
                    "total_amount": round(monthly_totals[month], 2)
                }
                for month in latest_months
            ]
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to predict monthly expenses: {error}"
        )

    finally:
        if connection is not None:
            connection.close()
