# app.py

from flask import Flask, request, jsonify
from flask_sqlalchemy import SQLAlchemy
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import os
from dotenv import load_dotenv
from flask_cors import CORS
import logging

# Load environment variables from .env file
load_dotenv()

# Initialize Flask app and config
app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Configure logging
logging.basicConfig(level=logging.INFO)

app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///college_chatbot.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# Database Models
class Timetable(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    day = db.Column(db.String(20), nullable=False)
    subject = db.Column(db.String(100), nullable=False)
    time = db.Column(db.String(50), nullable=False)

class ExamSchedule(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    subject = db.Column(db.String(100), nullable=False)
    exam_date = db.Column(db.String(50), nullable=False)

class Assignment(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(200), nullable=False)
    due_date = db.Column(db.String(50), nullable=False)
    description = db.Column(db.Text, nullable=True)

class StaffContact(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    department = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(100), nullable=False)
    phone = db.Column(db.String(20), nullable=True)

# Lost and Found and College Website Links - could be static for now
LOST_AND_FOUND_LINK = "https://college.edu/lost-and-found"
COLLEGE_WEBSITE_LINKS = {
    "library": "https://college.edu/library",
    "hostel": "https://college.edu/hostel",
    "sports": "https://college.edu/sports",
    "admin": "https://college.edu/admin"
}

# Load DialoGPT model and tokenizer from Hugging Face using env var
MODEL_NAME = os.getenv("HF_MODEL_NAME", "microsoft/DialoGPT-small")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

# Simple function to get bot response using DialoGPT
def get_bot_response(user_input, chat_history_ids=None):
    new_input_ids = tokenizer.encode(user_input + tokenizer.eos_token, return_tensors='pt')
    if chat_history_ids is not None:
        bot_input_ids = torch.cat([chat_history_ids, new_input_ids], dim=-1)
    else:
        bot_input_ids = new_input_ids
    chat_history_ids = model.generate(bot_input_ids, max_length=1000, pad_token_id=tokenizer.eos_token_id)
    bot_response = tokenizer.decode(chat_history_ids[:, bot_input_ids.shape[-1]:][0], skip_special_tokens=True)
    return bot_response, chat_history_ids

# In-memory dictionary to hold chat history per session (for demo purposes only)
chat_sessions = {}

# Routes with error handling and input validation
@app.route('/api/timetable', methods=['GET'])
def get_timetable():
    try:
        day = request.args.get('day')
        if day:
            day = day.capitalize()
            entries = Timetable.query.filter_by(day=day).all()
        else:
            entries = Timetable.query.all()
        result = [{"day": e.day, "subject": e.subject, "time": e.time} for e in entries]
        return jsonify(result), 200
    except Exception as e:
        logging.error(f"Error in get_timetable: {e}")
        return jsonify({"error": "Failed to fetch timetable"}), 500

@app.route('/api/exams', methods=['GET'])
def get_exam_schedule():
    try:
        exams = ExamSchedule.query.all()
        result = [{"subject": e.subject, "exam_date": e.exam_date} for e in exams]
        return jsonify(result), 200
    except Exception as e:
        logging.error(f"Error in get_exam_schedule: {e}")
        return jsonify({"error": "Failed to fetch exam schedule"}), 500

@app.route('/api/assignments', methods=['GET'])
def get_assignments():
    try:
        assignments = Assignment.query.all()
        result = [{"title": a.title, "due_date": a.due_date, "description": a.description} for a in assignments]
        return jsonify(result), 200
    except Exception as e:
        logging.error(f"Error in get_assignments: {e}")
        return jsonify({"error": "Failed to fetch assignments"}), 500

@app.route('/api/staff', methods=['GET'])
def get_staff_contacts():
    try:
        contacts = StaffContact.query.all()
        result = [{"name": s.name, "department": s.department, "email": s.email, "phone": s.phone} for s in contacts]
        return jsonify(result), 200
    except Exception as e:
        logging.error(f"Error in get_staff_contacts: {e}")
        return jsonify({"error": "Failed to fetch staff contacts"}), 500

@app.route('/api/lostfound', methods=['GET'])
def get_lost_and_found_link():
    return jsonify({"lost_and_found_link": LOST_AND_FOUND_LINK}), 200

@app.route('/api/college_links', methods=['GET'])
def get_college_links():
    return jsonify(COLLEGE_WEBSITE_LINKS), 200

@app.route('/api/chat', methods=['POST'])
def chat():
    try:
        data = request.json
        user_input = data.get('message')
        session_id = data.get('session_id')
        if not user_input or not session_id:
            return jsonify({"error": "Missing 'message' or 'session_id' in request"}), 400
        chat_history_ids = chat_sessions.get(session_id)
        bot_response, chat_history_ids = get_bot_response(user_input, chat_history_ids)
        # Save updated chat history
        chat_sessions[session_id] = chat_history_ids
        return jsonify({"response": bot_response}), 200
    except Exception as e:
        logging.error(f"Error in chat endpoint: {e}")
        return jsonify({"error": "Chatbot processing error"}), 500

# Initialize DB with some sample data (run once)
@app.before_first_request
def setup_db():
    db.create_all()
    try:
        if Timetable.query.count() == 0:
            sample_timetable = [
                Timetable(day="Monday", subject="Math", time="9:00 AM - 10:00 AM"),
                Timetable(day="Tuesday", subject="Physics", time="10:00 AM - 11:00 AM"),
                Timetable(day="Wednesday", subject="Chemistry", time="11:00 AM - 12:00 PM"),
            ]
            db.session.add_all(sample_timetable)
        if ExamSchedule.query.count() == 0:
            sample_exams = [
                ExamSchedule(subject="Math", exam_date="2024-05-10"),
                ExamSchedule(subject="Physics", exam_date="2024-05-12"),
            ]
            db.session.add_all(sample_exams)
        if Assignment.query.count() == 0:
            sample_assignments = [
                Assignment(title="Math Homework 1", due_date="2024-04-20", description="Solve problems 1-10"),
                Assignment(title="Physics Project", due_date="2024-04-25", description="Build a simple circuit"),
            ]
            db.session.add_all(sample_assignments)
        if StaffContact.query.count() == 0:
            sample_staff = [
                StaffContact(name="Dr. John Doe", department="Math", email="johndoe@college.edu", phone="1234567890"),
                StaffContact(name="Prof. Jane Smith", department="Physics", email="janesmith@college.edu", phone="0987654321"),
            ]
            db.session.add_all(sample_staff)
        db.session.commit()
    except Exception as e:
        logging.error(f"Error setting up sample data: {e}")

if __name__ == '__main__':
    # For development only; use a WSGI server for production
    app.run(host='0.0.0.0', port=5000, debug=True)
