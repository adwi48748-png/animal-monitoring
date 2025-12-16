// static/js/script.js

async function loadHealthStatus() {
    try {
        const res = await fetch('/health_status');
        const data = await res.json();
        const el = document.getElementById('health-status');
        if (!data || data.length === 0) {
            el.innerHTML = "<p>Tidak ada data</p>";
            return;
        }
        // ambil status terbaru (index 0)
        const latest = data[0];
        el.innerHTML = `
            <p><strong>Hewan:</strong> ${latest.jenis_hewan}</p>
            <p><strong>Status:</strong> ${latest.status}</p>
            <p><strong>Aktivitas:</strong> ${latest.tingkat_aktivitas.toFixed(2)}</p>
            <p><strong>Terakhir:</strong> ${latest.terakhir_terdeteksi}</p>
        `;
    } catch (err) {
        console.error(err);
    }
}

function loadRecommendations() {
    fetch("/health_recommendation_status")
        .then(res => res.json())
        .then(data => {
            let html = "";
            if (data.length === 0) {
                document.getElementById("recommendations").innerHTML =
                    "<p>Tidak ada rekomendasi hari ini</p>";
                return;
            }

            data.forEach(item => {
                html += `
                    <div class="rec-box">
                        <h3>${item.jenis_hewan} (${item.status})</h3>
                        <p>${item.rekomendasi}</p>
                    </div>
                `;
            });

            document.getElementById("recommendations").innerHTML = html;
        })
        .catch(err => {
            document.getElementById("recommendations").innerHTML =
                "<p>Error memuat rekomendasi</p>";
        });
}


async function loadHistory() {
    try {
        const res = await fetch('/health_history');
        const data = await res.json();
        const el = document.getElementById('health-history');
        if (!data || data.length === 0) {
            el.innerHTML = "<p>Belum ada riwayat deteksi</p>";
            return;
        }
        let html = `<table>
            <thead>
                <tr>
                    <th>Waktu</th>
                    <th>Hewan</th>
                    <th>Kepercayaan</th>
                    <th>Status</th>
                    <th>Aktivitas</th>
                    <th>Nafsu Makan</th>
                    <th>Kondisi Bulu</th>
                </tr>
            </thead>
            <tbody>`;
        data.forEach(r => {
            html += `
                <tr>
                    <td>${r.waktu_deteksi}</td>
                    <td>${r.jenis_hewan}</td>
                    <td>${(r.tingkat_kepercayaan * 100).toFixed(1)}%</td>
                    <td>${r.kondisi_kesehatan}</td>
                    <td>${r.tingkat_aktivitas.toFixed(2)}</td>
                    <td>${r.nafsu_makan}</td>
                    <td>${r.kondisi_bulu}</td>
                </tr>
            `;
        });
        html += "</tbody></table>";
        el.innerHTML = html;
    } catch (err) {
        console.error(err);
    }
}


async function loadDailyFinalStatus() {
    try {
        const res = await fetch('/daily_final_status');
        const data = await res.json();

        let html = "";
        for (let jenis in data) {
            const row = data[jenis];
            html += `
                <div class="status-box">
                    <h3>${jenis.toUpperCase()}</h3>
                    <p><b>Tanggal:</b> ${row.tanggal}</p>
                    <p><b>Status Akhir:</b> ${row.status_final}</p>
                    <p><b>Sehat:</b> ${row.persentase_sehat.toFixed(1)}%</p>
                    <p><b>Kurang Sehat:</b> ${row.persentase_kurang_sehat.toFixed(1)}%</p>
                    <p><b>Sakit:</b> ${row.persentase_sakit.toFixed(1)}%</p>
                </div>
                <hr>
            `;
        }

        document.getElementById("health-status").innerHTML = html;

    } catch (err) {
        console.error("Gagal memuat status akhir harian", err);
        document.getElementById("health-status").innerHTML = "<p>Gagal memuat data</p>";
    }
}

// load otomatis saat halaman dibuka
loadDailyFinalStatus();
setInterval(loadDailyFinalStatus, 15000); // refresh setiap 15 detik


// auto refresh tiap 5 detik
setInterval(() => {
    loadHealthStatus();
    loadRecommendations();
    loadHistory();
}, 5000);

document.addEventListener("DOMContentLoaded", () => {
    loadHealthStatus();
    loadRecommendations();
    loadHistory();
});
