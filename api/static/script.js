document.addEventListener('DOMContentLoaded', () => {
    // Navigation Logic
    const navItems = document.querySelectorAll('.nav-item');
    const frames = document.querySelectorAll('.frame');

    navItems.forEach(item => {
        item.addEventListener('click', () => {
            navItems.forEach(i => i.classList.remove('active'));
            frames.forEach(f => f.classList.remove('active'));

            item.classList.add('active');
            const targetId = item.id.replace('btn-', '').replace('-view', '') + '-frame';
            document.getElementById(targetId).classList.add('active');
        });
    });

    // Theme Toggle Logic
    const themeSwitch = document.getElementById('theme-switch');
    themeSwitch.addEventListener('click', () => {
        document.body.classList.toggle('light-theme');
        if (document.body.classList.contains('light-theme')) {
            themeSwitch.innerText = '☀️ الوضع النهاري';
        } else {
            themeSwitch.innerText = '🌙 الوضع الليلي';
        }
    });

    // Single Prediction Logic
    const btnPredict = document.getElementById('btn-predict');
    const btnClear = document.getElementById('btn-clear');
    const resultDisplay = document.getElementById('result-display');
    const resultText = document.getElementById('result-text');
    const probText = document.getElementById('prob-text');
    const reasonBox = document.getElementById('reason-box');
    const reasonText = document.getElementById('reason-text');

    btnPredict.addEventListener('click', async () => {
        const data = {
            no_of_dependents: parseInt(document.getElementById('no_of_dependents').value) || 0,
            education: parseInt(document.getElementById('education').value),
            self_employed: parseInt(document.getElementById('self_employed').value),
            income_annum: parseFloat(document.getElementById('income_annum').value) || 0,
            loan_amount: parseFloat(document.getElementById('loan_amount').value) || 0,
            loan_term: parseFloat(document.getElementById('loan_term').value) || 0,
            cibil_score: parseFloat(document.getElementById('cibil_score').value) || 0,
            residential_assets_value: parseFloat(document.getElementById('residential_assets_value').value) || 0,
            commercial_assets_value: parseFloat(document.getElementById('commercial_assets_value').value) || 0,
            luxury_assets_value: parseFloat(document.getElementById('luxury_assets_value').value) || 0,
            bank_asset_value: parseFloat(document.getElementById('bank_asset_value').value) || 0
        };

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(data)
            });

            const result = await response.json();

            resultDisplay.classList.remove('hidden');
            if (result.status === 'Approved') {
                resultText.innerText = '✅ تم قبول طلب القرض';
                resultText.style.color = '#22c55e';
                reasonBox.classList.add('hidden');
            } else {
                resultText.innerText = '❌ عذراً، القرض مرفوض';
                resultText.style.color = '#ef4444';
                reasonBox.classList.remove('hidden');
                reasonText.innerText = `💡 سبب الرفض المتوقع: ${result.reason || 'المعايير المالية غير مستوفاة'}`;
            }

            probText.innerText = `احتمالية الموافقة: ${(result.probability * 100).toFixed(2)}%`;

        } catch (error) {
            alert('حدث خطأ في الاتصال بالخادم. تأكد من تشغيل الـ API.');
        }
    });

    btnClear.addEventListener('click', () => {
        document.querySelectorAll('.grid-inputs input').forEach(input => input.value = '');
        resultDisplay.classList.add('hidden');
    });

    // Batch Prediction Logic
    const csvUpload = document.getElementById('csv-upload');
    const batchResults = document.getElementById('batch-results');
    const resultsTable = document.getElementById('results-table').querySelector('tbody');
    const exportSection = document.getElementById('export-section');
    let batchChart = null;

    csvUpload.addEventListener('change', (e) => {
        const file = e.target.files[0];
        if (!file) return;

        const reader = new FileReader();
        reader.onload = async (event) => {
            const text = event.target.result;
            const rows = text.split('\n').slice(1); // Basic CSV parsing (skip header)
            
            resultsTable.innerHTML = '';
            let approvedCount = 0;
            let rejectedCount = 0;

            for (const row of rows) {
                if (!row.trim()) continue;
                const cols = row.split(',');
                
                // Construct data based on expected CSV structure (loan_id, dependents, education, self_employed, income, amount, term, cibil, residential, commercial, luxury, bank, status)
                // We'll skip loan_id (cols[0]) and map others
                const data = {
                    no_of_dependents: parseInt(cols[1]),
                    education: (cols[2].trim() === 'Graduate' || cols[2].trim() === 'خريج') ? 0 : 1,
                    self_employed: (cols[3].trim() === 'Yes' || cols[3].trim() === 'نعم') ? 1 : 0,
                    income_annum: parseFloat(cols[4]),
                    loan_amount: parseFloat(cols[5]),
                    loan_term: parseFloat(cols[6]),
                    cibil_score: parseFloat(cols[7]),
                    residential_assets_value: parseFloat(cols[8]),
                    commercial_assets_value: parseFloat(cols[9]),
                    luxury_assets_value: parseFloat(cols[10]),
                    bank_asset_value: parseFloat(cols[11])
                };

                try {
                    const response = await fetch('/predict', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify(data)
                    });
                    const res = await response.json();

                    const tr = document.createElement('tr');
                    tr.innerHTML = `
                        <td>${cols[0] || 'Unknown'}</td>
                        <td>${data.cibil_score}</td>
                        <td class="${res.status === 'Approved' ? 'status-approved' : 'status-rejected'}">${res.status === 'Approved' ? 'موافق عليه' : 'مرفوض'}</td>
                        <td>${(res.probability * 100).toFixed(2)}%</td>
                    `;
                    resultsTable.appendChild(tr);

                    if (res.status === 'Approved') approvedCount++;
                    else rejectedCount++;

                } catch (err) { console.error(err); }
            }

            batchResults.classList.remove('hidden');
            exportSection.classList.remove('hidden');
            updateChart(approvedCount, rejectedCount);
        };
        reader.readAsText(file);
    });

    function updateChart(approved, rejected) {
        const ctx = document.getElementById('batchChart').getContext('2d');
        if (batchChart) batchChart.destroy();

        batchChart = new Chart(ctx, {
            type: 'pie',
            data: {
                labels: ['موافق عليه', 'مرفوض'],
                datasets: [{
                    data: [approved, rejected],
                    backgroundColor: ['#22c55e', '#ef4444'],
                    borderWidth: 0
                }]
            },
            options: {
                plugins: {
                    legend: {
                        position: 'bottom',
                        labels: { color: '#f8fafc', font: { family: 'Cairo' } }
                    }
                }
            }
        });
    }

    // Export to CSV Logic
    const btnExport = document.getElementById('btn-export');
    btnExport.addEventListener('click', () => {
        const rows = Array.from(resultsTable.querySelectorAll('tr'));
        // Unicode BOM for Arabic support in Excel
        let csvContent = "\uFEFFاسم العميل,درجة الائتمان,حالة التوقع,نسبة الثقة\n";

        rows.forEach(row => {
            const cols = Array.from(row.querySelectorAll('td')).map(td => td.innerText.replace(/,/g, ''));
            if (cols.length > 0) {
                csvContent += cols.join(",") + "\n";
            }
        });

        const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
        const url = URL.createObjectURL(blob);
        const link = document.createElement("a");
        link.setAttribute("href", url);
        link.setAttribute("download", "loan_results.csv");
        link.style.visibility = 'hidden';
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
    });
});
