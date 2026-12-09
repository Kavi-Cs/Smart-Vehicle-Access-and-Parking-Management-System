Smart Vehicle Management System – Backend

1. Overview

The backend is developed using FastAPI and PostgreSQL.

It manages:

* User registration and authentication.
* Vehicle registration and approval.
* Vehicle entry and exit events.
* Vehicle occupancy tracking.
* Unauthorized vehicle detection.
* Security alerts.
* Dashboard statistics.
* Communication with the computer vision module.

2. Technologies

* Python
* FastAPI
* PostgreSQL 16
* SQLAlchemy
* Docker
* JWT Authentication
* Argon2 password hashing

3. Prerequisites

Install the following:

* Python 3.13 (or another tested compatible version).
* Docker Desktop.
* Git.

4. Clone the repository

git clone https://github.com/Kavi-Cs/Smart-Vehicle-Access-and-Parking-Management-System.git
cd Smart-Vehicle-Access-and-Parking-Management-System

5. Set up the Python environment

macOS / Linux

cd backend
python3 -m venv .venv
source .venv/bin/activate

Windows 11

cd backend
py -3.13 -m venv .venv
.venv\Scripts\activate

6. Install dependencies

With the virtual environment activated:

python -m pip install --upgrade pip
pip install -r requirements.txt

7. Set up PostgreSQL using Docker

Make sure Docker Desktop is running.

Create a persistent PostgreSQL container:

docker run -d \
  --name smartvehicle-db \
  -e POSTGRES_USER=smartvehicle \
  -e POSTGRES_PASSWORD=CHANGE_THIS_PASSWORD \
  -e POSTGRES_DB=smartvehicle \
  -p 5432:5432 \
  -v smartvehicle_pgdata:/var/lib/postgresql/data \
  postgres:16

Replace CHANGE_THIS_PASSWORD with your own development password.

Check whether PostgreSQL is running:

docker ps

Note: If the container already exists, start it instead:

docker start smartvehicle-db

Do not delete the Docker volume when restarting the database.

8. Configure environment variables

Create a .env file inside the backend directory.

Copy the example:

macOS / Linux

cp .env.example .env

Windows PowerShell

Copy-Item .env.example .env

Edit .env and configure:

DATABASE_URL=postgresql+psycopg://smartvehicle:YOUR_DATABASE_PASSWORD@localhost:5432/smartvehicle
JWT_SECRET_KEY=YOUR_RANDOM_SECRET
CAMERA_API_KEY=YOUR_CAMERA_API_KEY

Use the same PostgreSQL password configured when creating your Docker container.

Generate unique secret keys for your local environment.

Never upload .env to GitHub.

9. Start the backend

Make sure:

* Docker Desktop is running.
* PostgreSQL is running.
* Your virtual environment is activated.
* Your .env file is configured.

Start FastAPI:

uvicorn main:app --reload

The backend should be available at:

http://127.0.0.1:8000

10. API documentation

FastAPI provides interactive API documentation.

Open:

http://127.0.0.1:8000/docs

Alternative documentation:

http://127.0.0.1:8000/redoc

The Swagger interface allows developers to inspect and test API endpoints.

11. Useful commands

Stop the backend:

Press CTRL + C.

Stop PostgreSQL:

docker stop smartvehicle-db

Start PostgreSQL again:

docker start smartvehicle-db

Check Docker containers:

docker ps

12. Important notes

* Each developer should maintain their own .env file.
* Never commit passwords, API keys or JWT secrets.
* Do not share production credentials through GitHub.
* PostgreSQL data is stored in a persistent Docker volume.
* The backend and database can run locally without a public cloud deployment.
* The computer vision module communicates with the backend through its API.