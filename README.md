# 🏥 BioGuard – AI-Based Biomedical Waste Management System

BioGuard is an **AI and IoT-based biomedical waste management and segregation system** designed to improve the safe and efficient handling of biomedical waste.

The current system uses **AI-based image classification, automated segregation, waste monitoring, and prediction modules**. A **metal sensor-based detection and sensor-fusion mechanism is planned as the next hardware enhancement** to improve the identification of metallic sharps such as needles and blades.

---

## 📌 Project Overview

Biomedical waste contains different types of hazardous and non-hazardous materials that require appropriate segregation and handling.

BioGuard addresses this challenge using **computer vision and automated hardware control**.

The current system analyzes waste using an AI-based classification pipeline and provides automated segregation and monitoring capabilities.

As a planned enhancement, an **inductive metal sensor** will be integrated with the existing system to provide an additional layer of detection for metallic objects. The future implementation will combine the AI prediction with the metal-sensor result through a **sensor-fusion and decision-making module**.

---

## 🎯 Objectives

* Automate biomedical waste identification and segregation.
* Use AI-based image classification for waste detection.
* Reduce manual handling of potentially hazardous biomedical waste.
* Monitor bin weight and waste accumulation.
* Provide real-time system and bin monitoring.
* Generate alerts for important waste-management conditions.
* Predict possible bin overflow based on waste accumulation.
* Provide a web-based dashboard for monitoring and analysis.
* **Integrate metal detection as a future enhancement for identifying metallic sharps.**

---

# ✨ Current Features

### 🤖 AI-Based Waste Classification

The system uses computer vision and machine learning to identify different types of biomedical waste.

The classification pipeline can process waste images and support live detection depending on the configured application modules.

### 🗑️ Automatic Waste Segregation

The system uses a servo-controlled mechanism to direct detected waste toward the appropriate category/bin.

### ⚖️ Weight Monitoring

A load cell with an HX711 amplifier can be used to measure accumulated waste weight.

### 📊 Bin Monitoring

The system monitors waste accumulation and provides information about bin status and capacity.

### 🔔 Alert System

The system provides alerts for important waste-management conditions such as bin capacity and system events.

### 📈 Waste Prediction

BioGuard tracks waste accumulation and provides prediction functionality to estimate potential overflow conditions.

### 🌐 Web Dashboard

The project includes a web-based interface for:

* Dashboard monitoring
* AI detection
* Waste classification
* Live monitoring
* Alerts
* Analytics
* Predictions
* Reports
* Recommendations
* System settings

---

# 🔬 Planned Metal Sensor Integration

A major planned enhancement of BioGuard is the integration of an **inductive metal proximity sensor**.

The purpose of this enhancement is to provide an additional detection mechanism for metallic biomedical waste such as:

* Needles
* Blades
* Metallic sharps
* Other metallic objects

### Planned Sensor-Fusion Workflow

```text
                Waste Input
                    │
          ┌─────────┴─────────┐
          ▼                   ▼
    Camera / Image       Metal Sensor
          │                   │
          ▼                   ▼
    AI Classification    Metal Detection
          │                   │
          └─────────┬─────────┘
                    ▼
             Sensor Fusion
                    │
                    ▼
            Decision Logic
                    │
                    ▼
           Waste Classification
                    │
                    ▼
          Automatic Segregation
```

For example, if a **metallic needle is present inside a glove**, the future system should be able to use:

1. **AI image classification** → identifies the visible object/material.
2. **Metal sensor** → detects the presence of metal.
3. **Decision logic** → evaluates both results.
4. **Final classification** → determines the appropriate segregation category.

This approach is intended to improve the reliability of detection compared with relying on image classification alone.

> **Current Status:** The metal sensor integration is **not yet implemented** in the current hardware system. It is planned as the next stage of development.

---

# 🧠 Waste Classification

BioGuard is designed to classify biomedical waste according to the categories implemented by the trained model and application logic.

Example categories include:

| Category          | Example                                 |
| ----------------- | --------------------------------------- |
| 🔴 Sharps         | Needles, blades and other sharp waste   |
| 🟠 Infectious     | Potentially infectious biomedical waste |
| 🟡 Contaminated   | Contaminated materials                  |
| 🟣 Pharmaceutical | Pharmaceutical-related waste            |
| 🟢 Recyclable     | Suitable recyclable materials           |
| ⚪ General         | General waste                           |

> The exact classification output depends on the trained model and configured application logic.

---

# 🏗️ Current System Architecture

```text
                    ┌─────────────────────┐
                    │    Waste Input      │
                    │ Image / Camera      │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ AI Detection &      │
                    │ Classification      │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Decision / Category │
                    │ Determination       │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Servo-Based         │
                    │ Segregation         │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Waste Bin           │
                    │ Monitoring          │
                    └──────────┬──────────┘
                               │
                  ┌────────────┴────────────┐
                  ▼                         ▼
          Weight Monitoring          Web Dashboard
                  │                         │
                  └────────────┬────────────┘
                               ▼
                     Analytics & Prediction
```

### Future Architecture

The metal sensor will be added between the waste input and final decision-making stage:

```text
Camera → AI Classification ──┐
                             ├──→ Sensor Fusion → Decision → Segregation
Metal Sensor ────────────────┘
```

---

# 🔧 Current Hardware Components

| Component    | Purpose                        |
| ------------ | ------------------------------ |
| Arduino      | Hardware control               |
| Load Cell    | Waste weight measurement       |
| HX711        | Load-cell signal amplification |
| Servo Motor  | Controls segregation mechanism |
| 16×2 I2C LCD | Displays system information    |
| Buzzer       | Audio alerts                   |
| Breadboard   | Hardware prototyping           |

### Planned Hardware

| Component              | Purpose                     | Status     |
| ---------------------- | --------------------------- | ---------- |
| Inductive Metal Sensor | Detect metallic sharps      | 🔄 Planned |
| Sensor-Fusion Logic    | Combine AI + sensor results | 🔄 Planned |

---

# 💻 Technologies Used

### AI & Backend

* Python
* Flask
* OpenCV
* Machine Learning
* YOLO-based detection/classification

### Frontend

* React.js
* JavaScript
* HTML
* CSS
* Tailwind CSS
* Vite

### Hardware

* Arduino
* C/C++
* Servo Motor
* Load Cell
* HX711
* I2C LCD
* Buzzer

### Development Tools

* Visual Studio Code
* Git
* GitHub
* Antigravity AI

---

# 📁 Project Structure

```text
Bio-Gurad/
│
├── app/
│   ├── routes/
│   ├── services/
│   ├── static/
│   └── templates/
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   └── views/
│   ├── package.json
│   └── vite.config.js
│
├── hardware/
│   ├── bioguard_sorter/
│   ├── i2c_scanner/
│   └── lcd_test/
│
├── tests/
│
├── app.py
├── server.py
├── main.py
├── config.py
├── requirements.txt
├── train_bioguard_model.py
├── build_exe.ps1
├── BioGuard.spec
├── README.md
└── .gitignore
```

---

# ⚙️ Installation

## 1. Clone the Repository

```bash
git clone https://github.com/DenishaAntonyRamyaa/Bio-Gurad.git
cd Bio-Gurad
```

## 2. Create a Python Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

## 3. Install Python Dependencies

```bash
pip install -r requirements.txt
```

## 4. Install Frontend Dependencies

```bash
cd frontend
npm install
```

## 5. Run the Frontend

```bash
npm run dev
```

## 6. Run the Backend

Open another terminal and run:

```bash
python server.py
```

or:

```bash
python app.py
```

depending on the configured entry point.

---

# 🔄 Current System Workflow

```text
1. Waste is introduced
        ↓
2. Camera/Image captures the waste
        ↓
3. AI model analyzes the waste
        ↓
4. Waste category is determined
        ↓
5. Servo mechanism performs segregation
        ↓
6. Waste enters the appropriate bin
        ↓
7. Weight/bin information is monitored
        ↓
8. Dashboard displays system information
        ↓
9. Analytics and prediction modules process the data
```

### Planned Workflow

```text
Waste
  ↓
AI Classification ───────┐
                         │
Metal Sensor ────────────┤  ← Future Integration
                         ↓
                  Sensor Fusion
                         ↓
                 Final Decision
                         ↓
                  Segregation
```

---

# 📊 Monitoring & Analytics

The dashboard provides functionality for:

* Waste classification
* Detection history
* Bin monitoring
* Weight information
* Alerts
* Waste analytics
* Predictions
* Reports
* Recommendations
* System activity

---

# 🧪 Testing

The project contains application testing files.

Run:

```bash
pytest
```

---

# 🚀 Future Enhancements

* 🔩 Integrate inductive metal sensor
* 🔄 Implement AI + metal-sensor fusion
* 🧠 Improve multi-object detection
* 📡 IoT-based remote monitoring
* ☁️ Cloud-based data storage
* 📱 Mobile application
* 🔔 SMS/email alerts
* 📈 Advanced waste-generation forecasting
* 🥧 Edge AI deployment using Raspberry Pi
* 🏥 Multi-hospital monitoring
* 📊 Advanced analytics and reporting
* 🔐 Improved role-based access control

---

# 👩‍💻 Project Development

BioGuard was developed as an academic project combining:

**Artificial Intelligence + Computer Vision + IoT + Embedded Systems + Web Development**

The project focuses on developing an automated biomedical waste-management solution while providing a pathway for future integration of **metal detection and sensor-fusion technology**.

---

# 📜 License

This project is developed for **academic and educational purposes**.

---

## ⭐ Acknowledgement

This project was developed using open-source technologies, AI-assisted development tools, and hardware prototyping.
