import os
import re
import uuid
import sqlite3
from datetime import date, datetime

import cv2
import pytesseract

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException,
)
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from passlib.context import CryptContext
pwd_context = CryptContext(
    schemes=["bcrypt"],
    deprecated="auto"
)
from pydantic import EmailStr
from database import (
    initialize_database,
    add_expense,
    get_all_expenses,
    get_user_by_email,
    create_user,
    get_budget,
    DATABASE_PATH,
)

# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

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


app = FastAPI(
    title="ExpenseWise API",
    description=(
        "Automated Receipt Parsing and "
        "Predictive Personal Budgeting System"
    ),
    version="1.5.0",
)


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
class SignupRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    email: EmailStr
    password: str = Field(min_length=6)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str

# =========================================================
# DATABASE INITIALIZATION
# =========================================================

@app.on_event("startup")
def startup_event():
    initialize_database()


# =========================================================
# SIGNUP AND LOGIN
# =========================================================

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
        "%d-%m-%Y",
        "%d/%m/%Y",
        "%d-%m-%y",
        "%d/%m/%y",
        "%d %b %Y",
        "%d %B %Y",
    ]

    for fmt in formats:
        try:
            return datetime.strptime(value, fmt).date().isoformat()
        except ValueError:
            continue

    cleaned = value.replace(".", "")

    for fmt in ("%d %b %Y", "%d %B %Y"):
        try:
            return datetime.strptime(cleaned, fmt).date().isoformat()
        except ValueError:
            continue

    return value


def parse_stored_date(value):
    """Convert a database date to a Python date object."""

    if not value:
        return None

    normalized = normalize_date(value)

    try:
        return date.fromisoformat(normalized)
    except (TypeError, ValueError):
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

    except HTTPException:
        raise

    except OSError as error:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to save receipt: {error}",
        )

    finally:
        await file.close()

    return file_path, original_name, unique_name


# =========================================================
# IMAGE PREPROCESSING
# =========================================================

def preprocess_image(image_path):
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Unable to read the receipt image.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    gray = cv2.resize(
        gray,
        None,
        fx=2,
        fy=2,
        interpolation=cv2.INTER_CUBIC,
    )

    gray = cv2.GaussianBlur(gray, (3, 3), 0)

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
# OCR TEXT EXTRACTION
# =========================================================

def extract_ocr_text(image_path):
    processed_image = preprocess_image(image_path)

    text_block = pytesseract.image_to_string(
        processed_image,
        config="--oem 3 --psm 6",
    )

    text_sparse = pytesseract.image_to_string(
        processed_image,
        config="--oem 3 --psm 11",
    )

    def score_text(text):
        amount_pattern = (
            r"(?<![\d.])"
            r"(?:\d{1,3}(?:,\d{3})+|\d+)"
            r"\.\d{2}(?!\d)"
        )

        amounts = re.findall(amount_pattern, text)
        letters = re.findall(r"[A-Za-z]", text)

        return len(amounts) * 5 + len(letters)

    if score_text(text_sparse) > score_text(text_block):
        return text_sparse

    return text_block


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
        "receipt", "invoice", "tax invoice", "total",
        "subtotal", "amount", "date", "time",
        "terminal", "cashier", "ticket", "gst",
        "vat", "tax", "cash", "change", "bank card",
        "approval", "thank you", "thankyou", "address",
        "phone", "telephone", "customer", "description",
        "quantity", "price", "table", "pax",
        "before vat", "open time", "pos id", "tax id",
    ]

    for line in lines[:10]:
        cleaned = re.sub(
            r"^[^A-Za-z]+|[^A-Za-z0-9&'. -]+$",
            "",
            line,
        ).strip()

        if len(cleaned) < 3:
            continue

        lower_line = cleaned.lower()

        if any(phrase in lower_line for phrase in ignored_phrases):
            continue

        if re.search(r"\b\d{3,}\b", cleaned):
            continue

        letters = re.findall(r"[A-Za-z]", cleaned)
        digits = sum(character.isdigit() for character in cleaned)

        if len(letters) < 4:
            continue

        if digits > len(cleaned) / 3:
            continue

        if len(letters) / len(cleaned) < 0.5:
            continue

        words = cleaned.split()

        if len(words) >= 4:
            short_words = sum(
                1 for word in words if len(word) <= 2
            )

            if short_words / len(words) >= 0.5:
                continue

            normalized_words = [
                re.sub(r"[^a-z]", "", word.lower())
                for word in words
            ]

            unique_ratio = (
                len(set(normalized_words)) / len(words)
            )

            if unique_ratio < 0.5:
                continue

        if re.search(r"(.)\1{3,}", cleaned, re.IGNORECASE):
            continue

        return cleaned

    return None


# =========================================================
# DATE DETECTION
# =========================================================

def find_date(text):
    patterns = [
        r"\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b",
        r"\b\d{1,2}[/-]\d{1,2}[/-]\d{4}\b",
        r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2}\b",
        (
            r"\b\d{1,2}\s+"
            r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
            r"[a-z]*\.?\s+\d{4}\b"
        ),
    ]

    for pattern in patterns:
        match = re.search(
            pattern,
            text or "",
            re.IGNORECASE,
        )

        if match:
            return match.group(0)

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


def find_total(text):
    lines = [
        re.sub(r"\s+", " ", line).strip()
        for line in (text or "").splitlines()
        if line.strip()
    ]

    amount_pattern = (
        r"(?<![A-Za-z])(?:₹|Rs\.?|INR)?\s*"
        r"(\d{1,3}(?:,\d{3})+|\d+)"
        r"(?:\.(\d{1,2}))?"
    )

    # First check specific final-payment labels
    priority_keywords = [
        r"\bgrand\s+total\b",
        r"\bnet\s+payable\b",
        r"\bamount\s+payable\b",
        r"\bbalance\s+due\b",
        r"\bamount\s+due\b",
        r"\btotal\s+due\b",
        r"\btotal\s+bill\b",
        r"\btotal\s+amount\b",
    ]

    for keyword in priority_keywords:
        for index, line in enumerate(lines):
            if re.search(keyword, line, re.IGNORECASE):
                search_lines = [line] + lines[index + 1:index + 3]

                for search_line in search_lines:
                    matches = list(re.finditer(
                        amount_pattern, search_line, re.IGNORECASE
                    ))
                    if matches:
                        match = matches[-1]
                        whole = match.group(1).replace(",", "")
                        decimal = match.group(2) or "00"
                        return f"{whole}.{decimal.ljust(2, '0')}"

    # Check explicit Total: or Total = labels.
    # Ignore standalone table-column headings.
    for index, line in enumerate(lines):
        if re.match(r"^total\s*[:=]", line, re.IGNORECASE):
            search_lines = [line] + lines[index + 1:index + 3]

            for search_line in search_lines:
                matches = list(re.finditer(
                    amount_pattern, search_line, re.IGNORECASE
                ))
                if matches:
                    match = matches[-1]
                    whole = match.group(1).replace(",", "")
                    decimal = match.group(2) or "00"
                    return f"{whole}.{decimal.ljust(2, '0')}"

    return None


# =========================================================
# AUTOMATIC EXPENSE CATEGORIZATION
# =========================================================

def categorize_expense(merchant, text):
    content = f"{merchant or ''} {text or ''}".lower()

    shopping_pattern = (
        r"\b("
        r"t[\s-]?shirt|pants|trousers|jeans|socks|"
        r"watches|watch|clothing|clothes|apparel|"
        r"garment|footwear|shoes|dress|jacket"
        r")\b"
    )

    if re.search(shopping_pattern, content, re.IGNORECASE):
        return "Shopping"

    category_keywords = {
        "Food": [
            "restaurant", "cafe", "coffee", "pizza",
            "burger", "sushi", "food", "bakery",
            "lunch", "dinner", "dining",
        ],
        "Groceries": [
            "grocery", "supermarket", "vegetables",
            "fruits", "milk", "provision store",
        ],
        "Transportation": [
            "petrol", "fuel", "gas station", "taxi",
            "uber", "ola", "bus", "train", "parking", "metro",
        ],
        "Healthcare": [
            "pharmacy", "medical store", "hospital",
            "clinic", "medicine", "healthcare",
        ],
        "Shopping": [
            "shopping", "clothing", "amazon", "fashion",
            "retail", "mall",
        ],
        "Utilities": [
            "electricity", "water bill", "internet",
            "broadband", "mobile recharge", "utility",
        ],
        "Entertainment": [
            "cinema", "movie", "theatre", "netflix",
            "concert", "entertainment",
        ],
    }

    for category, keywords in category_keywords.items():
        if any(keyword in content for keyword in keywords):
            return category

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

    if not os.path.isfile(file_path):
        raise HTTPException(
            status_code=404,
            detail="Receipt image not found. Please upload it again.",
        )

    return safe_filename


# =========================================================
# HOME
# =========================================================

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
# PREVIEW RECEIPT — DOES NOT SAVE AN EXPENSE
# =========================================================

@app.post("/preview-receipt")

async def preview_receipt(file: UploadFile = File(...)):
    print("🔥 PREVIEW RECEIPT ENDPOINT CALLED")
    file_path = None

    try:
        file_path, original_name, stored_filename = (
            await save_uploaded_file(file)
        )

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

        if expense_date:
            try:
                expense_date = date.fromisoformat(
                    expense_date
                ).isoformat()
            except ValueError:
                expense_date = ""

        numeric_amount = None

        if total_amount:
            try:
                candidate = float(
                    total_amount.replace(",", "")
                )

                if 0 < candidate <= 100000000:
                    numeric_amount = round(candidate, 2)

            except (ValueError, TypeError):
                numeric_amount = None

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
            "detected_amounts": amounts,
            "category": category or "Other",
            "raw_text": extracted_text,
            "saved_to_database": False,
        }

    except HTTPException:
        raise

    except Exception as error:
        if file_path and os.path.isfile(file_path):
            try:
                os.remove(file_path)
            except OSError:
                pass

        raise HTTPException(
            status_code=500,
            detail=f"Receipt preview failed: {error}",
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
#=======================================================
# MONTHLY SPENDING NOTIFICATIONS
# =========================================================

@app.get("/notifications/monthly")
def monthly_spending_notifications():

    connection = None

    try:
        today = date.today()
        current_month = today.strftime("%Y-%m")

        connection = sqlite3.connect(DATABASE_PATH)
        connection.row_factory = sqlite3.Row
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

@app.get("/expenses/prediction")
def predict_monthly_expenses():

    connection = None

    try:
        connection = sqlite3.connect(DATABASE_PATH)
        connection.row_factory = sqlite3.Row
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
                            expense_date=parsed_date.isoformat(),
                            amount=round(numeric_amount, 2),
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
        connection = sqlite3.connect(DATABASE_PATH)
        connection.row_factory = sqlite3.Row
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

        image_path = os.path.realpath(
            os.path.join(UPLOAD_FOLDER, safe_filename)
        )

        extension = os.path.splitext(safe_filename)[1].lower()
        media_type = MIME_TYPES.get(
            extension,
            "application/octet-stream",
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
        connection = sqlite3.connect(DATABASE_PATH)
        connection.row_factory = sqlite3.Row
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
        connection = sqlite3.connect(DATABASE_PATH)
        connection.row_factory = sqlite3.Row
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
        connection = sqlite3.connect(DATABASE_PATH)
        connection.row_factory = sqlite3.Row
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
        connection = sqlite3.connect(DATABASE_PATH)
        connection.row_factory = sqlite3.Row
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
        connection = sqlite3.connect(DATABASE_PATH)
        connection.row_factory = sqlite3.Row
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


# =========================================================
# SMART DUPLICATE RECEIPT DETECTOR
# =========================================================

@app.post("/check-duplicate")
def check_duplicate_receipt(expense: ReceiptConfirm):

    merchant = expense.merchant.strip().lower()
    expense_date = expense.expense_date.isoformat()
    amount = round(expense.amount, 2)
    filename = (expense.receipt_filename or "").strip().lower()

    connection = None

    try:
        connection = sqlite3.connect(DATABASE_PATH)
        connection.row_factory = sqlite3.Row
        cursor = connection.cursor()

        cursor.execute("""
            SELECT id, merchant, expense_date, amount, category,
                   receipt_filename
            FROM expenses
            WHERE (
                LOWER(TRIM(merchant)) = ?
                AND expense_date = ?
                AND ABS(ROUND(amount, 2) - ?) <= 1.00
            )
            OR (
                ? != ''
                AND LOWER(TRIM(COALESCE(receipt_filename, ''))) = ?
            )
        """, (
            merchant,
            expense_date,
            amount,
            filename,
            filename
        ))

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
