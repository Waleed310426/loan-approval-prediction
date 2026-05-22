import customtkinter as ctk
from tkinter import filedialog, messagebox, ttk
import pandas as pd
import joblib
import os
import numpy as np
import sys
import arabic_reshaper
from bidi.algorithm import get_display
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

# إعدادات الواجهة
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

def fix_text(text):
    """ تصحيح النصوص العربية لتظهر بشكل صحيح في عناصر CustomTkinter """
    if not text:
        return ""
    reshaped_text = arabic_reshaper.reshape(text)
    return get_display(reshaped_text)

def resource_path(relative_path):
    """ الحصول على المسار المطلق للموارد، يعمل في التطوير و PyInstaller """
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)

class LoanApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        # ملاحظة: العناوين الرسمية وصناديق الرسائل في ويندوز لا تحتاج fix_text
        self.title("نظام التنبؤ بموافقة القروض - مقرر تعلم الآلة")
        self.geometry("1150x800")
        
        self.base_dir = r"E:\ML-Project"
        
        model_p = resource_path(os.path.join("models", "best_model.pkl"))
        scaler_p = resource_path(os.path.join("models", "scaler.pkl"))
        
        if not os.path.exists(model_p):
            model_p = os.path.join(self.base_dir, "models", "best_model.pkl")
            scaler_p = os.path.join(self.base_dir, "models", "scaler.pkl")

        try:
            self.model = joblib.load(model_p)
            self.scaler = joblib.load(scaler_p)
        except:
            self.model = None
            # لا نستخدم fix_text هنا لأنها رسالة نظام
            messagebox.showwarning("تنبيه", "لم يتم العثور على النموذج المدرب. يرجى تشغيل ملف التدريب أولاً لإنشاء النموذج.")

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # القائمة الجانبية
        self.sidebar_frame = ctk.CTkFrame(self, width=220, corner_radius=0)
        self.sidebar_frame.grid(row=0, column=0, sticky="nsew")
        
        self.logo_label = ctk.CTkLabel(self.sidebar_frame, text="Machine Learning", font=ctk.CTkFont(size=20, weight="bold"))
        self.logo_label.pack(pady=30)

        self.btn_predict_view = ctk.CTkButton(self.sidebar_frame, text=fix_text("توقع فردي"), command=self.show_predict_frame)
        self.btn_predict_view.pack(pady=10, padx=20)

        self.btn_batch_view = ctk.CTkButton(self.sidebar_frame, text=fix_text("توقع دفعات (CSV)"), command=self.show_batch_frame)
        self.btn_batch_view.pack(pady=10, padx=20)

        self.info_label = ctk.CTkLabel(self.sidebar_frame, text=fix_text("إعداد / الطالب وليد العنسي"), font=ctk.CTkFont(size=14))
        self.info_label.pack(side="bottom", pady=20)

        self.appearance_mode_optionemenu = ctk.CTkOptionMenu(self.sidebar_frame, values=["Dark", "Light", "System"],
                                                                       command=self.change_appearance_mode_event)
        self.appearance_mode_optionemenu.pack(side="bottom", pady=10)
        self.appearance_mode_optionemenu.set("Dark")

        # الإطار الرئيسي
        self.main_frame = ctk.CTkFrame(self)
        self.main_frame.grid(row=0, column=1, padx=20, pady=20, sticky="nsew")
        
        self.show_predict_frame()

    def clear_main_frame(self):
        for widget in self.main_frame.winfo_children():
            widget.destroy()

    def show_predict_frame(self):
        self.clear_main_frame()
        
        header_frame = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        header_frame.pack(pady=20, fill="x")
        
        title = ctk.CTkLabel(header_frame, text=fix_text("مشروع مقرر تعلم الآلة"), 
                            font=ctk.CTkFont(size=32, weight="bold"), text_color="#1f538d")
        title.pack()
        
        subtitle = ctk.CTkLabel(header_frame, text=fix_text("نظام ذكي للتنبؤ بالموافقة على القروض"), font=ctk.CTkFont(size=20))
        subtitle.pack(pady=5)

        # شبكة الحقول
        entry_frame = ctk.CTkFrame(self.main_frame)
        entry_frame.pack(fill="both", expand=True, padx=30, pady=10)
        entry_frame.grid_columnconfigure((0, 1, 2, 3), weight=1)

        self.inputs = {}
        fields = [
            ("اسم مقدم الطلب", "applicant_name", "entry"),
            ("عدد أفراد الأسرة (المعالين)", "no_of_dependents", "entry"),
            ("المستوى التعليمي", "education", "menu", ["Graduate", "Not Graduate"]),
            ("هل لديك عمل حر؟", "self_employed", "menu", ["Yes", "No"]),
            ("إجمالي الدخل السنوي", "income_annum", "entry"),
            ("مبلغ القرض المطلوب", "loan_amount", "entry"),
            ("مدة القرض (بالسنوات)", "loan_term", "entry"),
            ("درجة الائتمان (CIBIL)", "cibil_score", "entry"),
            ("قيمة الأصول السكنية", "residential_assets_value", "entry"),
            ("قيمة الأصول التجارية", "commercial_assets_value", "entry"),
            ("قيمة الأصول الفاخرة", "luxury_assets_value", "entry"),
            ("قيمة أرصدة البنك", "bank_asset_value", "entry")
        ]

        for i, (label_text, key, type, *args) in enumerate(fields):
            row = i // 2
            col = (i % 2) * 2
            
            lbl = ctk.CTkLabel(entry_frame, text=fix_text(label_text), font=ctk.CTkFont(size=14))
            lbl.grid(row=row, column=col+1, padx=10, pady=12, sticky="e")
            
            if type == "entry":
                placeholder = fix_text(f"أدخل {label_text}")
                widget = ctk.CTkEntry(entry_frame, placeholder_text=placeholder, height=38, justify="right")
                widget.grid(row=row, column=col, padx=10, pady=12, sticky="ew")
            else:
                options = [fix_text(opt) for opt in args[0]]
                widget = ctk.CTkOptionMenu(entry_frame, values=options, height=38)
                widget.grid(row=row, column=col, padx=10, pady=12, sticky="ew")
                widget.set(options[0])
            
            self.inputs[key] = widget

        # الأزرار
        btn_frame = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        btn_frame.pack(pady=20)

        btn_predict = ctk.CTkButton(btn_frame, text=fix_text("تحليل القرض والتوقع"), fg_color="#28a745", 
                                   hover_color="#218838", font=ctk.CTkFont(size=16, weight="bold"), 
                                   command=self.predict_single, height=48, width=180)
        btn_predict.pack(side="left", padx=15)

        btn_clear = ctk.CTkButton(btn_frame, text=fix_text("إعادة تعيين الحقول"), fg_color="#6c757d", 
                                 hover_color="#5a6268", font=ctk.CTkFont(size=16),
                                 command=self.clear_fields, height=48, width=180)
        btn_clear.pack(side="left", padx=15)

        self.result_label = ctk.CTkLabel(self.main_frame, text="", font=ctk.CTkFont(size=34, weight="bold"))
        self.result_label.pack(pady=10)
        
        self.prob_label = ctk.CTkLabel(self.main_frame, text="", font=ctk.CTkFont(size=18))
        self.prob_label.pack()

        self.reason_label = ctk.CTkLabel(self.main_frame, text="", font=ctk.CTkFont(size=18, weight="bold"), text_color="#ffcc00")
        self.reason_label.pack(pady=10)

    def clear_fields(self):
        for key, widget in self.inputs.items():
            if isinstance(widget, ctk.CTkEntry):
                widget.delete(0, 'end')
        self.result_label.configure(text="")
        self.prob_label.configure(text="")
        if hasattr(self, 'reason_label'):
            self.reason_label.configure(text="")

    def predict_single(self):
        if not self.model:
            messagebox.showerror("خطأ", "النموذج غير متوفر. يرجى التأكد من تشغيل التدريب.")
            return

        try:
            def get_orig_val(val, mapping):
                for k, v in mapping.items():
                    if fix_text(k) == val:
                        return v
                return 0

            edu_map = {"Graduate": 0, "Not Graduate": 1}
            emp_map = {"Yes": 1, "No": 0}

            data = {
                'no_of_dependents': int(self.inputs['no_of_dependents'].get()),
                'education': get_orig_val(self.inputs['education'].get(), edu_map),
                'self_employed': get_orig_val(self.inputs['self_employed'].get(), emp_map),
                'income_annum': float(self.inputs['income_annum'].get()),
                'loan_amount': float(self.inputs['loan_amount'].get()),
                'loan_term': float(self.inputs['loan_term'].get()),
                'cibil_score': float(self.inputs['cibil_score'].get()),
                'residential_assets_value': float(self.inputs['residential_assets_value'].get()),
                'commercial_assets_value': float(self.inputs['commercial_assets_value'].get()),
                'luxury_assets_value': float(self.inputs['luxury_assets_value'].get()),
                'bank_asset_value': float(self.inputs['bank_asset_value'].get())
            }
            
            df_input = pd.DataFrame([data])
            scaled_data = self.scaler.transform(df_input)
            
            prediction = self.model.predict(scaled_data)[0]
            probability = self.model.predict_proba(scaled_data)[0][1]

            if prediction == 1:
                self.result_label.configure(text=fix_text("✅ تم قبول طلب القرض"), text_color="#28a745")
                self.reason_label.configure(text="")
            else:
                self.result_label.configure(text=fix_text("❌ عذراً، القرض مرفوض"), text_color="#dc3545")
                
                reason = "لم تستوفِ جميع المعايير المطلوبة للموافقة."
                if data['cibil_score'] < 500:
                    reason = "درجة الائتمان (CIBIL Score) منخفضة جداً وذات مخاطرة عالية."
                elif data['cibil_score'] < 600:
                    reason = "درجة الائتمان (CIBIL Score) بحاجة إلى تحسين."
                elif data['loan_amount'] > (data['income_annum'] * 4):
                    reason = "مبلغ القرض المطلوب كبير جداً مقارنة بدخلك السنوي."
                elif data['loan_term'] > 15 and data['cibil_score'] < 700:
                    reason = "مدة السداد طويلة جداً مع درجة ائتمان غير مدعومة بقوة."
                elif (data['residential_assets_value'] + data['bank_asset_value']) < (data['loan_amount'] * 0.5):
                    reason = "الضمانات المتاحة غير كافية بالنسبة لمبلغ القرض المرتفع."
                
                self.reason_label.configure(text=fix_text(f"💡 سبب الرفض المتوقع: {reason}"))
            
            self.prob_label.configure(text=fix_text(f"احتمالية الموافقة: {probability*100:.2f}%"))

        except Exception as e:
            messagebox.showerror("خطأ في البيانات", f"يرجى إدخال أرقام صحيحة في جميع الحقول المطلوبة.\nالتفاصيل: {e}")

    def show_batch_frame(self):
        self.clear_main_frame()
        
        title = ctk.CTkLabel(self.main_frame, text=fix_text("معالجة بيانات دفعات من ملف CSV"), 
                            font=ctk.CTkFont(size=28, weight="bold"), text_color="#1f538d")
        title.pack(pady=30)

        self.btn_upload = ctk.CTkButton(self.main_frame, text=fix_text("اختيار ملف البيانات"), 
                                       command=self.upload_csv, height=45)
        self.btn_upload.pack(pady=10)

        self.table_frame = ctk.CTkFrame(self.main_frame)
        self.table_frame.pack(fill="both", expand=True, padx=30, pady=20)

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Treeview", background="#2b2b2b", foreground="white", fieldbackground="#2b2b2b", borderwidth=0)
        style.configure("Treeview.Heading", background="#1f538d", foreground="white", font=('Arial', 11, 'bold'))

        self.tree = ttk.Treeview(self.table_frame, columns=("Name", "Score", "Status", "Confidence"), show='headings')
        self.tree.heading("Name", text=fix_text("اسم العميل"))
        self.tree.heading("Score", text=fix_text("درجة الائتمان"))
        self.tree.heading("Status", text=fix_text("حالة التوقع"))
        self.tree.heading("Confidence", text=fix_text("نسبة الثقة"))
        
        self.tree.column("Name", anchor="center")
        self.tree.column("Score", anchor="center")
        self.tree.column("Status", anchor="center")
        self.tree.column("Confidence", anchor="center")
        
        self.tree.pack(fill="both", expand=True)

        # حاوية للرسم البياني
        self.chart_frame = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        self.chart_frame.pack(fill="both", expand=True, pady=10)

        self.btn_export = ctk.CTkButton(self.main_frame, text=fix_text("حفظ النتائج في ملف Excel"), 
                                       fg_color="#28a745", command=self.export_excel, state="disabled", height=45)
        self.btn_export.pack(pady=20)

    def upload_csv(self):
        file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
        if file_path:
            try:
                df = pd.read_csv(file_path)
                df.columns = df.columns.str.strip()
                self.batch_df = df.copy()
                
                df_proc = df.copy()
                if 'loan_id' in df_proc.columns:
                    df_proc = df_proc.drop('loan_id', axis=1)
                
                df_proc = df_proc.apply(lambda x: x.str.strip() if x.dtype == "object" else x)
                df_proc['education'] = df_proc['education'].map({'Graduate': 0, 'Not Graduate': 1})
                df_proc['self_employed'] = df_proc['self_employed'].map({'Yes': 1, 'No': 0})
                
                if 'loan_status' in df_proc.columns:
                    df_proc = df_proc.drop('loan_status', axis=1)
                
                scaled = self.scaler.transform(df_proc)
                preds = self.model.predict(scaled)
                probs = self.model.predict_proba(scaled)[:, 1]
                
                self.batch_df['Prediction'] = ["Approved" if p == 1 else "Rejected" for p in preds]
                self.batch_df['Confidence'] = [f"{pr*100:.2f}%" for pr in probs]
                
                for i in self.tree.get_children():
                    self.tree.delete(i)
                
                for index, row in self.batch_df.iterrows():
                    name = row.get('applicant_name', f"ID: {index}")
                    status_txt = "موافق عليه" if row['Prediction'] == "Approved" else "مرفوض"
                    self.tree.insert("", "end", values=(name, row['cibil_score'], fix_text(status_txt), row['Confidence']))
                
                self.btn_export.configure(state="normal")
                
                # رسم بياني
                self.draw_pie_chart()
                
                messagebox.showinfo("نجاح", "تم تحليل ملف البيانات بنجاح.")

            except Exception as e:
                messagebox.showerror("خطأ", f"تعذر تحليل الملف. يرجى التأكد من الصيغة الصحيحة.\n{e}")

    def draw_pie_chart(self):
        for widget in self.chart_frame.winfo_children():
            widget.destroy()
            
        approved = len(self.batch_df[self.batch_df['Prediction'] == "Approved"])
        rejected = len(self.batch_df) - approved
        
        fig = Figure(figsize=(5, 3), dpi=100)
        fig.patch.set_facecolor('#2b2b2b') # match dark mode
        ax = fig.add_subplot(111)
        ax.pie([approved, rejected], labels=[fix_text("موافق"), fix_text("مرفوض")], 
               colors=['#28a745', '#dc3545'], autopct='%1.1f%%', textprops={'color':"w"})
        
        canvas = FigureCanvasTkAgg(fig, master=self.chart_frame)
        canvas.draw()
        canvas.get_tk_widget().pack()

    def export_excel(self):
        file_path = filedialog.asksaveasfilename(defaultextension=".xlsx", filetypes=[("Excel files", "*.xlsx")])
        if file_path:
            self.batch_df.to_excel(file_path, index=False)
            messagebox.showinfo("نجاح", "تم تصدير ملف النتائج بنجاح.")

    def change_appearance_mode_event(self, new_appearance_mode: str):
        ctk.set_appearance_mode(new_appearance_mode)

if __name__ == "__main__":
    app = LoanApp()
    app.mainloop()
