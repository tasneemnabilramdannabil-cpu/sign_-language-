
# ============================================================
# integration.py
# Arabic Sign Language Recognition Project
# Team 4 - Person 3 (Integration)
#
# الهدف:
# ربط واجهة الكاميرا (app.py) بنظام تكوين الجمل وتحويل
# النص إلى صوت (speech_module.py).
#
# ملاحظة:
# هذا الملف يمثل طبقة الربط بين أجزاء المشروع.
# سيتم إضافة الموديل الحقيقي بعد استلام كود Team 3.
# ============================================================


# استيراد الكلاسات المسؤولة عن تكوين الجمل وتحويل النص إلى صوت
from speech_module import SentenceBuilder, ArabicTTS


class SignLanguageIntegration:
    """
    الكلاس الرئيسي المسؤول عن عملية Integration.

    الوظائف الأساسية:
        1. استقبال الكلمات التي يتعرف عليها الموديل.
        2. التحقق من نسبة ثقة كل توقع.
        3. تجميع الكلمات في جمل مفهومة.
        4. تحديد وقت إنهاء الجملة تلقائياً.
        5. إنشاء الصوت من الجملة النهائية.
        6. توفير الجملة والصوت لواجهة المستخدم.
    """

    def __init__(self, min_confidence=0.80):
        """
        تهيئة جميع المكونات المطلوبة.

        Parameters:
            min_confidence (float):
                أقل نسبة ثقة مطلوبة لقبول توقع الموديل.
                القيمة الافتراضية 0.80 (80%).
        """

        # إنشاء كائن مسؤول عن تجميع الكلمات
        self.sentence_builder = SentenceBuilder()

        # إنشاء كائن مسؤول عن تحويل النص العربي إلى صوت
        self.tts = ArabicTTS()

        # تحديد أقل نسبة ثقة مقبولة
        self.min_confidence = min_confidence

    # --------------------------------------------------------
    # 1. استقبال توقعات الموديل (Receive Predictions)
    # --------------------------------------------------------

    def add_prediction(self, word, confidence):
        """
        استقبال الكلمة الناتجة من الموديل وإضافتها للجملة.

        Parameters:
            word (str):
                الكلمة التي تعرف عليها الموديل.

            confidence (float):
                نسبة ثقة الموديل في التوقع.

        Returns:
            bool:
                True إذا تم قبول التوقع.
                False إذا تم رفضه.
        """

        # التأكد من وجود كلمة صالحة
        if not word:
            return False

        # التأكد من أن نسبة الثقة داخل النطاق الصحيح
        if not isinstance(confidence, (int, float)):
            return False

        if not 0 <= confidence <= 1:
            return False

        # رفض الكلمة إذا كانت نسبة الثقة أقل من الحد المطلوب
        if confidence < self.min_confidence:
            return False

        # إضافة الكلمة إلى SentenceBuilder
        # وهو يتولى منع تكرار نفس الكلمة خلال مدة dedup_sec
        self.sentence_builder.add_word(word)

        return True

    # --------------------------------------------------------
    # 2. فحص الجملة وإنهاؤها تلقائياً
    # --------------------------------------------------------

    def check_and_finalize(self):
        """
        فحص الجملة الحالية لمعرفة إذا كان يجب إنهاؤها.

        يتم الاعتماد على should_finalize() الموجودة في
        SentenceBuilder.

        يتم إنهاء الجملة عند:
            1. مرور مدة التوقف المحددة بين الكلمات.
            2. الوصول إلى الحد الأقصى لعدد الكلمات.

        Returns:
            dict:
                يحتوي على الجملة والصوت عند إنهاء الجملة.

            None:
                إذا لم يحن وقت إنهاء الجملة.
        """

        # التأكد من وجود كلمات في الجملة
        if self.sentence_builder.is_empty():
            return None

        # التحقق من شروط إنهاء الجملة
        if self.sentence_builder.should_finalize():

            # تنفيذ عملية إنهاء الجملة وتحويلها إلى صوت
            return self.finalize_sentence()

        return None

    # --------------------------------------------------------
    # 3. إنهاء الجملة وإنشاء الصوت
    # --------------------------------------------------------

    def finalize_sentence(self):
        """
        استخراج الجملة النهائية وإنشاء الصوت الخاص بها.

        Returns:
            dict:
                {
                    "text": الجملة النهائية,
                    "audio": البيانات الصوتية
                }

            None:
                إذا لم توجد كلمات لإنهاء الجملة.

        ملاحظة:
            synthesize() تنشئ البيانات الصوتية فقط.
            تشغيل الصوت سيتم ربطه بواجهة المستخدم لاحقاً.
        """

        # التأكد من أن الجملة ليست فارغة
        if self.sentence_builder.is_empty():
            return None

        # استخراج الجملة ومسح الكلمات من SentenceBuilder
        sentence = self.sentence_builder.finalize()

        # تحويل الجملة إلى صوت باستخدام ArabicTTS
        audio = self.tts.synthesize(sentence)

        # إرجاع النص والصوت في شكل منظم
        return {
            "text": sentence,
            "audio": audio
        }

    # --------------------------------------------------------
    # 4. الحصول على النص الحالي
    # --------------------------------------------------------

    def get_current_text(self):
        """
        إرجاع الكلمات التي تم تجميعها حتى الآن.

        يمكن استخدام هذه الدالة لعرض النص مباشرة
        داخل واجهة المستخدم (Streamlit).
        """

        return self.sentence_builder.text

    # --------------------------------------------------------
    # 5. حذف آخر كلمة
    # --------------------------------------------------------

    def remove_last_word(self):
        """
        حذف آخر كلمة تمت إضافتها إلى الجملة.

        يمكن ربط هذه الدالة بزر Undo في واجهة المستخدم.
        """

        return self.sentence_builder.remove_last()

    # --------------------------------------------------------
    # 6. مسح الجملة الحالية
    # --------------------------------------------------------

    def clear_sentence(self):
        """
        مسح جميع الكلمات الموجودة في الجملة الحالية.

        يمكن ربط هذه الدالة بزر Clear Text في app.py.
        """

        self.sentence_builder.clear()


# ============================================================
# 7. اختبار Integration بشكل مستقل
# ============================================================

if __name__ == "__main__":

    # إنشاء كائن من كلاس Integration
    integration = SignLanguageIntegration()

    # إضافة كلمات تجريبية لمحاكاة نتائج الموديل
    # سيتم استبدال هذه القيم بنتائج الموديل الحقيقي لاحقاً
    integration.add_prediction("مرحبا", 0.95)
    integration.add_prediction("كيف", 0.92)
    integration.add_prediction("حالك", 0.97)

    # عرض الجملة الحالية
    print("Current text:", integration.get_current_text())

    # إنهاء الجملة يدوياً لاختبار عملية الربط
    result = integration.finalize_sentence()

    # التأكد من وجود نتيجة
    if result is not None:

        print("Final sentence:", result["text"])

        # التأكد من نجاح إنشاء الصوت
        if result["audio"] is not None:
            print("Audio generated successfully.")

        else:
            print("Audio generation failed.")

    else:
        print("No sentence to finalize.")


# ============================================================
# END OF integration.py
# ============================================================
