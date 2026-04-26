const API_KEY = "874df0cff432d75a6857c5f7bb1e5e85"; // your key

// Update UI helper
function update(id, val) {
    const el = document.getElementById(id);
    if (el) el.innerText = val;
}

// Gauge update function
function updateGauge(score) {
    console.log("Gauge score:", score);

    const needle = document.querySelector(".needle");
    if (!needle) {
        console.error("Needle NOT found");
        return;
    }

    const angle = (score / 100) * 180 - 90;
    needle.style.transform = `rotate(${angle}deg)`;
}

// Fetch weather + AQI
async function fetchData(lat, lon) {
    try {
        const air = `https://api.openweathermap.org/data/2.5/air_pollution?lat=${lat}&lon=${lon}&appid=${API_KEY}`;
        const weather = `https://api.openweathermap.org/data/2.5/weather?lat=${lat}&lon=${lon}&appid=${API_KEY}&units=metric`;

        const [aRes, wRes] = await Promise.all([
            fetch(air),
            fetch(weather)
        ]);

        const a = await aRes.json();
        const w = await wRes.json();

        // ✅ Safe AQI extraction
        const aqi = a?.list?.[0]?.main?.aqi ? a.list[0].main.aqi * 50 : 50;

        const temp = w?.main?.temp ?? 25;
        const hum = w?.main?.humidity ?? 50;
        const loc = w?.name ?? "Unknown";

        // Store locally
        localStorage.setItem("aqi", aqi);
        localStorage.setItem("temp", temp);
        localStorage.setItem("hum", hum);
        localStorage.setItem("location", loc);

        // Update UI
        update("aqi", aqi);
        update("temp", temp);
        update("hum", hum);
        update("location", loc);

        // Call prediction
        sendPrediction(aqi, temp, hum);

    } catch (err) {
        console.error("Weather fetch error:", err);
    }
}

// Send data to Flask
async function sendPrediction(aqi = 50, temp = 25, hum = 50) {

    const data = {
        EMF_mG: 5,
        AQI: aqi,
        Temperature_C: temp,
        "Humidity_%": hum,
        Oxygen_Level: 98
    };

    try {
        const res = await fetch("http://127.0.0.1:5000/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(data)
        });

        if (!res.ok) {
            console.error("Server error:", await res.text());
            update("serverStatus", "SERVER ERROR");
            return;
        }

        const result = await res.json();
        console.log("Prediction:", result);

        update("status", result.prediction);
        updateGauge(result.risk_score || 0);

        update("serverStatus", "SERVER ONLINE");

        loadHistory();

    } catch (err) {
        console.error("Prediction error:", err);
        update("serverStatus", "SERVER OFFLINE");
    }
}
// Load history from Flask
async function loadHistory() {
    try {
        const res = await fetch("http://127.0.0.1:5000/history");
        const data = await res.json();

        const table = document.getElementById("historyTable");
        if (!table) return;

        table.innerHTML = "";

        if (!data.records || data.records.length === 0) {
            table.innerHTML = `<tr><td colspan="8">No predictions yet</td></tr>`;
            return;
        }

        data.records.forEach(r => {
            const row = `
                <tr>
                    <td>${new Date(r.timestamp).toLocaleString()}</td>
                    <td>${r.inputs.EMF_mG}</td>
                    <td>${r.inputs.AQI}</td>
                    <td>${r.inputs.Temperature_C}</td>
                   <td>${r.inputs["Humidity_%"]}</td>
                    <td>${r.inputs.Oxygen_Level}</td>
                    <td>${r.prediction}</td>
                    <td>${r.risk_score}</td>
                </tr>
            `;
            table.innerHTML += row;
        });

    } catch (err) {
        console.error("History error:", err);
    }
}
async function checkServer() {
    try {
        const res = await fetch("http://127.0.0.1:5000/health");
        const data = await res.json();

        console.log("Health:", data);

        if (data.status === "ok" || data.status === "online") {
            update("serverStatus", "SERVER ONLINE");
        } else {
            update("serverStatus", "SERVER OFFLINE");
        }
    } catch (err) {
    console.error("Prediction error:", err);
    // Only log, don't immediately scare user
}
}
// Get user location
function init() {
    checkServer(); // ✅ ADD THIS

    if (navigator.geolocation) {
        navigator.geolocation.getCurrentPosition(pos => {
            const lat = pos.coords.latitude;
            const lon = pos.coords.longitude;
            fetchData(lat, lon);
        }, () => {
            fetchData(13.0827, 80.2707);
        });
    } else {
        fetchData(13.0827, 80.2707);
    }

    loadHistory();
}

// Run on page load
window.onload = init;
