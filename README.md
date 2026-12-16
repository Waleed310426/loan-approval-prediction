<div align="center">
  <h1>💰 Loan Approval Prediction | نظام التنبؤ بالموافقة على القروض</h1>
  <p>Machine Learning Model & API for Loan Prediction | نموذج تعلم آلي وواجهة برمجية للتنبؤ بالقروض</p>
  
  <p>
    <a href="#english">🇬🇧 English</a> • <a href="#arabic">🇸🇦 العربية</a>
  </p>

  ![Award](https://img.shields.io/badge/🏆_1st_Place_Winner-4th_Artifact_Exhibition-F59E0B?style=for-the-badge&logoColor=white)
  ![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
  ![Machine Learning](https://img.shields.io/badge/Machine_Learning-FF6F00?style=for-the-badge&logo=scikit-learn&logoColor=white)
  ![API](https://img.shields.io/badge/API-009688?style=for-the-badge&logo=postman&logoColor=white)
</div>

---

> ### 🏆 إشادة وتكريم رسمي | Official Award & Recognition
> تتقدم **كلية الحاسبات وتكنولوجيا المعلومات بجامعة العلوم والتكنولوجيا** بخالص الشكر والتقدير للمطور **وليد محسن يحيى العنسي** لمشاركته الفاعلة وحصوله على **المركز الأول 🥇** في معرض المشاريع الطلابية الرابع (**4 Artifact**) من خلال مشروعه المتميز **"نظام التنبؤ بالموافقة على القروض"**، تثميناً للجهود والإبداع وما أظهره من تميز في نمذجة وتطبيق وعرض المشروع.

---

<br>

## 📸 Dashboards & Interface | واجهة النظام
<div align="center">
  <img src="./screenshots/loan_1.png" width="45%" alt="Screenshot 1" />
  <img src="./screenshots/loan_2.jpg" width="45%" alt="Screenshot 2" />
  <br>
  <img src="./screenshots/loan_3.jpg" width="45%" alt="Screenshot 3" />
</div>

<br>

## 📊 Data Analysis & Model Charts | المخططات البيانية وتحليل النماذج

**1. Target Variable Analysis | تحليل المتغير المستهدف:**  
Shows the distribution of loan statuses across the dataset: 2,656 approved (62.2%) vs. 1,613 rejected (37.8%). | يوضح توزيع حالات القروض في البيانات: 2,656 طلباً مقبولاً (62.2%) مقابل 1,613 مرفوضاً (37.8%).

![01 - Target Variable Analysis](./screenshots/01_target_variable_analysis.png)

**2. CIBIL Score Analysis | تحليل درجة الائتمان (CIBIL Score):**  
Compares CIBIL score histograms and box plots by loan status, showing that higher credit scores strongly drive approvals. | يقارن توزيع درجات الائتمان حسب حالة القرض، ويُظهر أن الدرجات الأعلى ترتبط بشكل مباشر بقبول القرض.

![02 - CIBIL Score Analysis](./screenshots/02_cibil_score_analysis.png)

**3. Correlation Heatmap | خريطة الارتباط الحرارية:**  
Displays correlations across numerical and engineered features, highlighting strong links between annual income, loan amount, and asset values. | يعرض معاملات الارتباط بين المتغيرات الرقمية والمشتقة، مبرزاً العلاقة القوية بين الدخل السنوي وقيمة القرض والأصول.

![03 - Correlation Heatmap](./screenshots/03_correlation_heatmap.png)

**4. Feature Distributions by Loan Status | توزيع الخصائص حسب حالة القرض (Box Plots):**  
Compares key financial features (`income_annum`, `loan_amount`, `cibil_score`, `total_assets`, `loan_to_income`) between approved and rejected applications. | يقارن توزيع الخصائص المالية الرئيسية بين الطلبات المقبولة والمرفوضة باستخدام مخططات الصندوق.

![04 - Feature Distributions by Loan Status](./screenshots/04_feature_distributions_box_plots.png)

**5. Loan Amount vs Annual Income | مبلغ القرض مقابل الدخل السنوي:**  
Visualizes the linear relationship between requested loan amount and annual income across approved and rejected applicants. | يوضح العلاقة الخطية بين مبلغ القرض المطلوب والدخل السنوي للمتقدمين المقبولين والمرفوضين.

![05 - Loan Amount vs Annual Income](./screenshots/05_loan_amount_vs_annual_income.png)

**6. Categorical Features Analysis | تحليل المتغيرات الفئوية:**  
Shows loan approval and rejection counts across education level (`Graduate` / `Not Graduate`) and self-employment status (`No` / `Yes`). | يعرض أعداد القبول والرفض حسب المستوى التعليمي وحالة العمل الحر.

![06 - Categorical Features Analysis](./screenshots/06_categorical_features_analysis.png)

**7. Violin Plots — Feature Distributions | مخططات الكمان لتوزيع الخصائص:**  
Illustrates the probability density and spread of `cibil_score`, `income_annum`, and `loan_amount` for each loan status. | يوضح كثافة التوزيع وانتشار درجة الائتمان والدخل السنوي ومبلغ القرض لكل حالة قرض.

![07 - Violin Plots — Feature Distributions](./screenshots/07_violin_plots_feature_distributions.png)

**8. Pair Plot — Key Features | المخطط الزوجي للخصائص الرئيسية:**  
Reveals pairwise relationships and class separation across `cibil_score`, `income_annum`, `loan_amount`, and `total_assets`. | يكشف العلاقات الثنائية ومدى انفصال الفئات بين درجة الائتمان والدخل ومبلغ القرض وإجمالي الأصول.

![08 - Pair Plot — Key Features](./screenshots/08_pair_plot_key_features.png)

**9. Engineered Features Distribution | توزيع الميزات الهندسية المشتقة:**  
Compares the distributions of the engineered `Asset Coverage Ratio` and `Loan to Income Ratio` features by loan status. | يقارن توزيع الميزات المشتقة (نسبة تغطية الأصول ونسبة القرض إلى الدخل) حسب حالة القرض.

![09 - Engineered Features Distribution](./screenshots/09_engineered_features_distribution.png)

**10. Outlier Detection (IQR Method) | اكتشاف القيم الشاذة بطريقة IQR:**  
Applies the IQR method across six numerical features, detecting 52 outliers in `Residential Assets Value` and none in the remaining features. | يطبّق طريقة المدى الربيعي (IQR) لاكتشاف القيم الشاذة، محدداً 52 قيمة شاذة في قيمة الأصول السكنية فقط.

![10 - Outlier Detection (IQR Method)](./screenshots/10_outlier_detection_iqr.png)

**11. All 6 Models — Performance Comparison | مقارنة أداء النماذج الستة:**  
Benchmarks KNN, Logistic Regression, SVM, XGBoost, Random Forest, and Decision Tree across Accuracy, Precision, Recall, F1 Score, and ROC-AUC. | يقارن أداء النماذج الستة عبر مقاييس الدقة والضبط والاسترجاع وF1 وROC-AUC.

![11 - All 6 Models — Performance Comparison](./screenshots/11_models_performance_comparison.png)

**12. Confusion Matrix — Decision Tree | مصفوفة الارتباك لنموذج شجرة القرار:**  
Shows the Decision Tree test-set predictions with 323 true rejections, 531 true approvals, and zero misclassifications. | يعرض نتائج مصفوفة الارتباك لنموذج شجرة القرار على بيانات الاختبار (323 رفضاً صحيحاً، 531 قبولاً صحيحاً، وصفر أخطاء).

![12 - Confusion Matrix - Decision Tree](./screenshots/12_confusion_matrix_decision_tree.png)

**13. ROC Curves — All 6 Models | منحنيات ROC للنماذج الستة:**  
Compares ROC curves across all six classifiers, with Decision Tree, Random Forest, and XGBoost achieving AUC=1.000, SVM 0.993, Logistic Regression 0.974, and KNN 0.965. | يقارن منحنيات ROC لجميع النماذج، حيث حققت شجرة القرار والغابة العشوائية وXGBoost مساحة AUC=1.000.

![13 - ROC Curves — All 6 Models](./screenshots/13_roc_curves_all_6_models.png)

<br>

<a id="english"></a>
## 🇬🇧 English Documentation

> ### 🏆 Official Award & Recognition
> The **Faculty of Computing and Information Technology at the University of Science and Technology** extends its sincere thanks and appreciation to developer **Waleed Mohsen Yahya Al-Ansi** for his active participation and for winning **1st Place 🥇** at the **4th Student Projects Exhibition (4 Artifact)** with his distinguished project **"Loan Approval Prediction System"**, in recognition of his efforts, creativity, and excellence in modeling, implementation, and project presentation.

### 📌 About the Project
The **Loan Approval Prediction System** leverages advanced **Machine Learning** algorithms to evaluate applicant data and predict the likelihood of loan approval. This comprehensive project includes data analysis notebooks, trained ML models, an API for integration, and a graphical user interface (GUI) for easy interaction.

### 🌟 Features
- **🧠 Predictive Modeling:** Built with scikit-learn to analyze financial attributes and assess credit risk.
- **🔌 RESTful API:** Exposes endpoints to send JSON data and receive instant predictions (Postman collection included).
- **🖥️ Desktop Application:** A Python-based GUI (`desktop_app.py`) allowing staff to input data easily.
- **📊 Jupyter Notebooks:** Complete data exploratory analysis, preprocessing, and model training workflow.

### ⚙️ How to Run

1. **Prerequisites:**
   - Install **Python 3.x**.
   - Create and activate a virtual environment (`venv`).
   - Install dependencies: `pip install -r requirements.txt` (if provided) or install `pandas`, `scikit-learn`, `flask`.
2. **Run Desktop App:**
   - Execute the application:
     ```bash
     python desktop_app.py
     ```
3. **API Integration:**
   - Import `Loan_Approval_API.postman_collection.json` into Postman to test the prediction endpoints.

<br>

---

<a id="arabic"></a>
## 🇸🇦 دليل المشروع (العربية)

### 📌 عن المشروع
**نظام التنبؤ بالموافقة على القروض** هو تطبيق يعتمد على **التعلم الآلي (Machine Learning)** لتقييم بيانات المتقدمين والتنبؤ باحتمالية قبول القرض. المشروع متكامل ويشمل تحليل البيانات، نماذج مدربة، واجهة برمجية (API)، وواجهة مستخدم رسومية (GUI) لتسهيل العمل.

### 🌟 المميزات
- **🧠 نماذج التنبؤ:** بناء نماذج دقيقة لتحليل المخاطر الائتمانية والبيانات المالية.
- **🔌 واجهة برمجية (API):** توفير نقاط اتصال (Endpoints) لاستقبال وإرسال بيانات التنبؤ لحظياً (تم إرفاق ملف Postman).
- **🖥️ تطبيق مكتبي:** واجهة رسومية بسيطة (`desktop_app.py`) لإدخال بيانات العميل والحصول على النتيجة.
- **📊 تحليل البيانات:** دفاتر تفاعلية (Notebooks) توضح مراحل تنظيف البيانات وتدريب النماذج.

### ⚙️ كيفية التشغيل

1. **المتطلبات الأساسية:**
   - تثبيت **Python 3.x**.
   - تفعيل البيئة الافتراضية `venv`.
   - تثبيت المكتبات اللازمة مثل `pandas` و `scikit-learn`.
2. **تشغيل واجهة المستخدم:**
   - نفذ الأمر التالي في موجه الأوامر:
     ```bash
     python desktop_app.py
     ```
3. **تجربة الـ API:**
   - استورد ملف `Loan_Approval_API.postman_collection.json` في برنامج Postman لاختبار نقاط الاتصال.

<br>

---

<div align="center">
  <p>Built by <b>Waleed Mohsen Al-Ansi</b></p>
  <p>📞 +967 773 157 823</p>
</div>
