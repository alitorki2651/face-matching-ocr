"""Centralized bilingual (English and Persian) error catalog and label helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from id_verification.schemas.common import ErrorDetail

FIELD_LABELS_FA: dict[str, str] = {
    "national_card_image": "تصویر کارت ملی",
    "face_image": "تصویر چهره",
    "face_video": "ویدئوی چهره",
    "image": "تصویر",
    "national_id": "کد ملی",
    "first_name": "نام",
    "last_name": "نام خانوادگی",
    "father_name": "نام پدر",
    "birth_date": "تاریخ تولد",
    "challenge_token": "توکن چالش",
}

NATIONAL_ID_REASONS_FA: dict[str, str] = {
    "EMPTY_NATIONAL_ID": "کد ملی خالی است",
    "NO_DIGITS_FOUND": "رقمی در کد ملی یافت نشد",
    "INVALID_LENGTH": "تعداد ارقام کد ملی معتبر نیست",
    "REPEATED_DIGITS": "همه ارقام کد ملی یکسان است",
    "CHECKSUM_MISMATCH": "رقم کنترل کد ملی مطابقت ندارد",
}

BIRTH_DATE_REASONS_FA: dict[str, str] = {
    "EMPTY_BIRTH_DATE": "تاریخ تولد خالی است",
    "UNPARSEABLE_DATE": "فرمت تاریخ قابل تشخیص نیست",
    "YEAR_OUT_OF_RANGE": "سال در بازه مجاز نیست",
    "INVALID_JALALI_DATE": "تاریخ شمسی نامعتبر است",
}

CHALLENGE_FAILURE_REASONS_FA: dict[str, str] = {
    "ACTIVE_LIVENESS_MODEL_UNAVAILABLE": "مدل تشخیص زنده بودن فعال در دسترس نیست",
    "INSUFFICIENT_LANDMARK_FRAMES": "تعداد فریم‌های دارای نقاط چهره کافی نیست",
    "CHALLENGE_BLINK_NOT_DETECTED": "پلک زدن تشخیص داده نشد",
    "CHALLENGE_TURN_LEFT_NOT_DETECTED": "چرخش سر به چپ تشخیص داده نشد",
    "CHALLENGE_TURN_RIGHT_NOT_DETECTED": "چرخش سر به راست تشخیص داده نشد",
    "CHALLENGE_LOOK_UP_NOT_DETECTED": "نگاه به بالا تشخیص داده نشد",
    "CHALLENGE_LOOK_DOWN_NOT_DETECTED": "نگاه به پایین تشخیص داده نشد",
}


@dataclass(frozen=True)
class BilingualTemplate:
    """Pair of English and Persian message templates mapped to an API error code."""

    code: str
    en: str
    fa: str

    def render(self, **kwargs: Any) -> tuple[str, str, str]:
        """Format both language templates with shared keyword arguments."""
        return self.code, self.en.format(**kwargs), self.fa.format(**kwargs)


ERROR_CATALOG: dict[str, BilingualTemplate] = {
    # Authentication & rate limiting
    "UNAUTHORIZED_DEFAULT": BilingualTemplate(
        code="UNAUTHORIZED",
        en="Authentication credentials required or invalid.",
        fa="اطلاعات احراز هویت الزامی یا نامعتبر است.",
    ),
    "UNAUTHORIZED_INVALID_API_KEY": BilingualTemplate(
        code="UNAUTHORIZED",
        en="Invalid API key.",
        fa="کلید API نامعتبر است.",
    ),
    "UNAUTHORIZED_BEARER_NOT_CONFIGURED": BilingualTemplate(
        code="UNAUTHORIZED",
        en="Bearer token authentication is not configured.",
        fa="احراز هویت با توکن Bearer پیکربندی نشده است.",
    ),
    "UNAUTHORIZED_INVALID_BEARER": BilingualTemplate(
        code="UNAUTHORIZED",
        en="Invalid or expired bearer token.",
        fa="توکن Bearer نامعتبر یا منقضی شده است.",
    ),
    "UNAUTHORIZED_MISSING_CREDENTIALS": BilingualTemplate(
        code="UNAUTHORIZED",
        en="Missing API key or bearer token.",
        fa="کلید API یا توکن Bearer ارسال نشده است.",
    ),
    "RATE_LIMIT_EXCEEDED": BilingualTemplate(
        code="RATE_LIMIT_EXCEEDED",
        en="Rate limit exceeded. Retry after {retry_after_seconds} seconds.",
        fa="تعداد درخواست‌ها از حد مجاز فراتر رفته است. لطفاً پس از {retry_after_seconds} ثانیه دوباره تلاش کنید.",
    ),
    # Active liveness challenges
    "CHALLENGE_REPLAYED": BilingualTemplate(
        code="CHALLENGE_REPLAYED",
        en="Challenge token has already been used.",
        fa="توکن چالش قبلاً استفاده شده است.",
    ),
    "CHALLENGE_EXPIRED": BilingualTemplate(
        code="CHALLENGE_EXPIRED",
        en="Liveness challenge token has expired.",
        fa="توکن چالش تشخیص زنده بودن منقضی شده است.",
    ),
    "CHALLENGE_INVALID_TOKEN": BilingualTemplate(
        code="CHALLENGE_INVALID",
        en="Invalid liveness challenge token.",
        fa="توکن چالش تشخیص زنده بودن نامعتبر است.",
    ),
    "CHALLENGE_MALFORMED_TOKEN": BilingualTemplate(
        code="CHALLENGE_INVALID",
        en="Malformed liveness challenge token.",
        fa="ساختار توکن چالش تشخیص زنده بودن نامعتبر است.",
    ),
    "CHALLENGE_UNSUPPORTED_ACTION": BilingualTemplate(
        code="CHALLENGE_INVALID",
        en="Unsupported action in challenge token.",
        fa="اقدام پشتیبانی‌نشده در توکن چالش وجود دارد.",
    ),
    "CHALLENGE_TOKEN_REQUIRED": BilingualTemplate(
        code="CHALLENGE_TOKEN_REQUIRED",
        en="Active liveness challenge token is required by server policy.",
        fa="ارسال توکن چالش زنده بودن فعال طبق سیاست سرور الزامی است.",
    ),
    "LIVENESS_DISABLED": BilingualTemplate(
        code="LIVENESS_DISABLED",
        en="Liveness detection is disabled in server configuration.",
        fa="تشخیص زنده بودن در پیکربندی سرور غیرفعال است.",
    ),
    # Upload & media validation
    "FILE_TOO_LARGE_UPLOAD": BilingualTemplate(
        code="FILE_TOO_LARGE",
        en="Uploaded '{field_name}' exceeds maximum size of {max_mb} MB.",
        fa="حجم فایل ارسالی «{field_fa}» از حداکثر مجاز ({max_mb} مگابایت) بیشتر است.",
    ),
    "EMPTY_FILE": BilingualTemplate(
        code="EMPTY_FILE",
        en="Uploaded '{field_name}' is empty.",
        fa="فایل ارسالی «{field_fa}» خالی است.",
    ),
    "FILE_TOO_LARGE_IMAGE": BilingualTemplate(
        code="FILE_TOO_LARGE",
        en="Image '{field_name}' exceeds maximum allowed size.",
        fa="حجم تصویر «{field_fa}» از حداکثر مجاز بیشتر است.",
    ),
    "UNSUPPORTED_IMAGE_FORMAT": BilingualTemplate(
        code="UNSUPPORTED_IMAGE_FORMAT",
        en="Image '{field_name}' must be a valid JPEG or PNG file (detected: {mime_en}).",
        fa="تصویر «{field_fa}» باید یک فایل معتبر JPEG یا PNG باشد (فرمت تشخیص‌داده‌شده: {mime_fa}).",
    ),
    "IMAGE_RESOLUTION_TOO_LARGE": BilingualTemplate(
        code="IMAGE_RESOLUTION_TOO_LARGE",
        en="Image '{field_name}' exceeds maximum pixel count.",
        fa="تعداد پیکسل‌های تصویر «{field_fa}» از حد مجاز بیشتر است.",
    ),
    "MALFORMED_IMAGE": BilingualTemplate(
        code="MALFORMED_IMAGE",
        en="Image '{field_name}' is corrupted or cannot be decoded.",
        fa="تصویر «{field_fa}» خراب است یا قابل رمزگشایی نیست.",
    ),
    "IMAGE_TOO_SMALL": BilingualTemplate(
        code="IMAGE_TOO_SMALL",
        en="Image '{field_name}' resolution is too small for reliable analysis.",
        fa="وضوح تصویر «{field_fa}» برای بررسی قابل اعتماد بسیار کم است.",
    ),
    "FILE_TOO_LARGE_VIDEO": BilingualTemplate(
        code="FILE_TOO_LARGE",
        en="Video exceeds maximum allowed size of {max_mb} MB.",
        fa="حجم ویدئو از حداکثر مجاز ({max_mb} مگابایت) بیشتر است.",
    ),
    "UNSUPPORTED_VIDEO_FORMAT": BilingualTemplate(
        code="UNSUPPORTED_VIDEO_FORMAT",
        en="Video must be MP4, MOV, or WebM (detected: {mime_en}).",
        fa="فرمت ویدئو باید MP4، MOV یا WebM باشد (فرمت تشخیص‌داده‌شده: {mime_fa}).",
    ),
    "MALFORMED_VIDEO_CONTAINER": BilingualTemplate(
        code="MALFORMED_VIDEO",
        en="Uploaded video container cannot be opened or decoded.",
        fa="فایل ویدئوی ارسالی قابل باز کردن یا رمزگشایی نیست.",
    ),
    "MALFORMED_VIDEO_STREAM": BilingualTemplate(
        code="MALFORMED_VIDEO",
        en="Video has invalid streams, unsupported codec, or insufficient resolution.",
        fa="ویدئو دارای جریان نامعتبر، کدک پشتیبانی‌نشده یا وضوح ناکافی است.",
    ),
    "VIDEO_TOO_SHORT": BilingualTemplate(
        code="VIDEO_TOO_SHORT",
        en="Video duration ({duration:.1f}s) is below minimum {min_seconds:.1f}s.",
        fa="مدت زمان ویدئو ({duration:.1f} ثانیه) کمتر از حداقل مجاز ({min_seconds:.1f} ثانیه) است.",
    ),
    "VIDEO_TOO_LONG": BilingualTemplate(
        code="VIDEO_TOO_LONG",
        en="Video duration ({duration:.1f}s) exceeds maximum {max_seconds:.1f}s.",
        fa="مدت زمان ویدئو ({duration:.1f} ثانیه) بیشتر از حداکثر مجاز ({max_seconds:.1f} ثانیه) است.",
    ),
    # Card OCR & field validation
    "CARD_FORMAT_UNKNOWN": BilingualTemplate(
        code="CARD_FORMAT_UNKNOWN",
        en="Could not reliably classify card as old or new Iranian National ID format.",
        fa="نوع کارت ملی (هوشمند جدید یا قدیمی) با اطمینان قابل تشخیص نبود.",
    ),
    "CARD_OCR_PORTRAIT_NOT_DETECTED": BilingualTemplate(
        code="CARD_PORTRAIT_NOT_DETECTED",
        en="Portrait photo could not be reliably detected on the National ID card.",
        fa="عکس چهره روی کارت ملی با اطمینان تشخیص داده نشد.",
    ),
    "INVALID_NATIONAL_ID": BilingualTemplate(
        code="INVALID_NATIONAL_ID",
        en="National ID failed validation ({reason_en}).",
        fa="اعتبارسنجی کد ملی ناموفق بود ({reason_fa}).",
    ),
    "INVALID_BIRTH_DATE": BilingualTemplate(
        code="INVALID_BIRTH_DATE",
        en="Birth date could not be validated ({reason_en}).",
        fa="تاریخ تولد قابل تأیید نبود ({reason_fa}).",
    ),
    "MISSING_FIELD": BilingualTemplate(
        code="MISSING_FIELD",
        en="Required field '{field_name}' could not be read from card.",
        fa="فیلد الزامی «{field_fa}» از روی کارت خوانده نشد.",
    ),
    "LOW_OCR_CONFIDENCE": BilingualTemplate(
        code="LOW_OCR_CONFIDENCE",
        en="OCR confidence for '{field_name}' ({confidence:.2f}) is below threshold ({threshold:.2f}).",
        fa="میزان اطمینان OCR برای فیلد «{field_fa}» ({confidence:.2f}) کمتر از حد آستانه ({threshold:.2f}) است.",
    ),
    # Face quality & verification
    "CARD_PORTRAIT_NOT_DETECTED": BilingualTemplate(
        code="CARD_PORTRAIT_NOT_DETECTED",
        en="Could not detect a usable portrait on the National ID card.",
        fa="تصویر چهره قابل استفاده‌ای روی کارت ملی تشخیص داده نشد.",
    ),
    "FACE_NOT_DETECTED": BilingualTemplate(
        code="FACE_NOT_DETECTED",
        en="No usable human face detected in the image.",
        fa="چهره قابل استفاده‌ای در تصویر تشخیص داده نشد.",
    ),
    "MULTIPLE_FACES_DETECTED": BilingualTemplate(
        code="MULTIPLE_FACES_DETECTED",
        en="Multiple faces detected; submit an image showing only one person.",
        fa="چند چهره در تصویر تشخیص داده شد؛ لطفاً تصویری ارسال کنید که فقط یک نفر در آن باشد.",
    ),
    "LOW_QUALITY_FACE_TOO_SMALL": BilingualTemplate(
        code="LOW_QUALITY_FACE_TOO_SMALL",
        en="Detected face is too small or far from the camera.",
        fa="چهره تشخیص‌داده‌شده بیش از حد کوچک یا از دوربین دور است.",
    ),
    "LOW_QUALITY_FACE_CLIPPED": BilingualTemplate(
        code="LOW_QUALITY_FACE_CLIPPED",
        en="Face is partially outside the frame; center your face cleanly.",
        fa="بخشی از چهره خارج از کادر است؛ لطفاً چهره خود را دقیقاً در مرکز قرار دهید.",
    ),
    "LOW_QUALITY_BLURRY": BilingualTemplate(
        code="LOW_QUALITY_BLURRY",
        en="Face image is too blurry; hold the camera steady.",
        fa="تصویر چهره بیش از حد تار است؛ لطفاً دوربین را ثابت نگه دارید.",
    ),
    "LOW_QUALITY_LIGHTING": BilingualTemplate(
        code="LOW_QUALITY_LIGHTING",
        en="Face lighting is too dark or overexposed; use even front lighting.",
        fa="نور چهره بیش از حد کم یا بیش از حد زیاد است؛ از نور یکنواخت روبرو استفاده کنید.",
    ),
    "LOW_QUALITY_SELFIE_GENERIC": BilingualTemplate(
        code="LOW_QUALITY",
        en="Selfie quality is insufficient.",
        fa="کیفیت تصویر سلفی کافی نیست.",
    ),
    "FACE_MATCH_INCONCLUSIVE": BilingualTemplate(
        code="FACE_MATCH_INCONCLUSIVE",
        en="Face similarity falls in the borderline manual-review range; submit a clearer front-lit selfie.",
        fa="میزان شباهت چهره در محدوده مرزی بررسی دستی قرار دارد؛ لطفاً سلفی واضح‌تری با نور مناسب ارسال کنید.",
    ),
    "FACE_MISMATCH": BilingualTemplate(
        code="FACE_MISMATCH",
        en="Submitted selfie does not match the National ID card portrait.",
        fa="سلفی ارسالی با عکس چهره روی کارت ملی مطابقت ندارد.",
    ),
    # Video verification & liveness
    "VIDEO_TOO_FEW_FRAMES": BilingualTemplate(
        code="VIDEO_TOO_FEW_FRAMES",
        en="Could not decode enough frames from the uploaded video.",
        fa="تعداد فریم‌های قابل رمزگشایی از ویدئوی ارسالی کافی نیست.",
    ),
    "VIDEO_MULTIPLE_FACES_DETECTED": BilingualTemplate(
        code="MULTIPLE_FACES_DETECTED",
        en="Multiple faces detected in video; ensure only one person is visible.",
        fa="چند چهره در ویدئو تشخیص داده شد؛ مطمئن شوید فقط یک نفر در تصویر دیده می‌شود.",
    ),
    "VIDEO_FACE_NOT_DETECTED": BilingualTemplate(
        code="FACE_NOT_DETECTED",
        en="Face could not be reliably detected across enough video frames.",
        fa="چهره در تعداد کافی از فریم‌های ویدئو با اطمینان تشخیص داده نشد.",
    ),
    "VIDEO_QUALITY_INSUFFICIENT": BilingualTemplate(
        code="VIDEO_QUALITY_INSUFFICIENT",
        en="Video quality is too blurry, dark, overexposed, or distant for verification.",
        fa="کیفیت ویدئو برای احراز هویت بیش از حد تار، کم‌نور، پرنور یا دور است.",
    ),
    "STATIC_IMAGE_DETECTED": BilingualTemplate(
        code="STATIC_IMAGE_DETECTED",
        en="Video appears static with insufficient natural facial movement.",
        fa="ویدئو ثابت به نظر می‌رسد و حرکت طبیعی کافی در چهره مشاهده نشد.",
    ),
    "PLANAR_SPOOF_SUSPECTED": BilingualTemplate(
        code="PLANAR_SPOOF_SUSPECTED",
        en="Detected flat 2D movement without natural 3D facial perspective changes.",
        fa="حرکت مسطح دوبعدی بدون تغییرات طبیعی پرسپکتیو سه‌بعدی چهره تشخیص داده شد.",
    ),
    "SCREEN_REPLAY_SUSPECTED": BilingualTemplate(
        code="SCREEN_REPLAY_SUSPECTED",
        en="Screen moire or replay artifacts detected in video.",
        fa="آثار بازپخش از صفحه‌نمایش یا الگوی موآره در ویدئو تشخیص داده شد.",
    ),
    "PASSIVE_LIVENESS_FAILED": BilingualTemplate(
        code="PASSIVE_LIVENESS_FAILED",
        en="Passive anti-spoofing check did not confirm a live face.",
        fa="بررسی غیرفعال ضدجعل، زنده بودن چهره را تأیید نکرد.",
    ),
    "FACE_TRACKING_INCONSISTENT": BilingualTemplate(
        code="FACE_TRACKING_INCONSISTENT",
        en="Face identity changed or became unstable during video (consistency={consistency:.2f}).",
        fa="هویت چهره در طول ویدئو تغییر کرد یا ناپایدار شد (پایداری={consistency:.2f}).",
    ),
    "ACTIVE_CHALLENGE_FAILED": BilingualTemplate(
        code="ACTIVE_CHALLENGE_FAILED",
        en="Requested liveness actions were not completed ({failures_en}).",
        fa="اقدامات درخواستی تشخیص زنده بودن تکمیل نشد ({failures_fa}).",
    ),
    "TRACKING_INCONCLUSIVE": BilingualTemplate(
        code="TRACKING_INCONCLUSIVE",
        en="Could not maintain continuous face tracking across the video.",
        fa="ردیابی پیوسته چهره در طول ویدئو برقرار نماند.",
    ),
    "VIDEO_FACE_MATCH_INCONCLUSIVE": BilingualTemplate(
        code="VIDEO_FACE_MATCH_INCONCLUSIVE",
        en="Video face match falls in the manual review band.",
        fa="میزان تطبیق چهره در ویدئو در محدوده بررسی دستی قرار دارد.",
    ),
    "VIDEO_FACE_MISMATCH": BilingualTemplate(
        code="VIDEO_FACE_MISMATCH",
        en="Person in the video does not match the National ID card portrait.",
        fa="شخص حاضر در ویدئو با عکس چهره روی کارت ملی مطابقت ندارد.",
    ),
}


def get_field_label_fa(field_name: str) -> str:
    """Return a natural Persian label for an API field name."""
    return FIELD_LABELS_FA.get(field_name, field_name)


def get_challenge_failure_fa(code: str) -> str:
    """Return a Persian description for an active liveness failure code."""
    return CHALLENGE_FAILURE_REASONS_FA.get(code, code)


def get_bilingual_error(template_key: str, **kwargs: Any) -> tuple[str, str, str]:
    """Resolve an error code along with formatted English and Persian messages."""
    template = ERROR_CATALOG[template_key]
    params = dict(kwargs)
    if "field_name" in params and "field_fa" not in params:
        params["field_fa"] = get_field_label_fa(str(params["field_name"]))
    return template.render(**params)


def build_error_detail(
    template_key: str,
    *,
    field: str | None = None,
    **kwargs: Any,
) -> ErrorDetail:
    """Construct an ErrorDetail model populated with both English and Persian messages."""
    code, message_en, message_fa = get_bilingual_error(template_key, **kwargs)
    return ErrorDetail(
        code=code,
        message_en=message_en,
        message_fa=message_fa,
        field=field,
    )

