import os
import sqlite3
try:
    from utils import DATABASE_PATH
except ImportError:
    from src.utils import DATABASE_PATH

def get_dashboard_metrics():
    """Fetches key statistics and chart parameters from the SQLite database."""
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    
    try:
        # Check if table exists
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='student_records'")
        table_exists = cursor.fetchone()
        if not table_exists:
            return get_default_stats()
            
        records = cursor.execute("SELECT * FROM student_records").fetchall()
        total_records = len(records)
        
        if total_records == 0:
            return get_default_stats()
            
        # 1. KPI calculations
        placed_count = sum(1 for r in records if r['placement_status'] == 'Placed')
        not_placed_count = sum(1 for r in records if r['placement_status'] == 'Not Placed')
        
        avg_placement = int(round(sum(r['placement_probability'] or 0 for r in records) / total_records))
        
        # Resume score averages
        res_records = [r for r in records if r['predicted_domain'] is not None]
        avg_resume = int(round(sum(r['placement_probability'] or 0 for r in res_records) / len(res_records))) if res_records else 72
        
        avg_cgpa = round(sum(r['cgpa'] for r in records) / total_records, 2)
        avg_tech = round(sum(r['technical_skills'] for r in records) / total_records, 2)
        avg_comm = round(sum(r['communication_skills'] for r in records) / total_records, 2)
        
        avg_projects = round(sum(r['projects_completed'] for r in records) / total_records, 2)
        avg_certifications = round(sum(r['certifications'] for r in records) / total_records, 2)
        avg_internships = round(sum(r['internship_experience'] for r in records) / total_records, 2)
        
        # Scatter points for latest 50 entries
        scatter_points = []
        for r in records[-50:]:
            scatter_points.append({
                'cgpa': r['cgpa'],
                'probability': r['placement_probability'] or 0
            })
            
        stats = {
            "total_records": total_records,
            "avg_placement": avg_placement,
            "avg_resume": avg_resume,
            "avg_cgpa": avg_cgpa
        }
        
        chart_data = {
            "placed_count": placed_count,
            "not_placed_count": not_placed_count,
            "avg_tech": avg_tech,
            "avg_comm": avg_comm,
            "avg_projects": avg_projects,
            "avg_certifications": avg_certifications,
            "avg_internships": avg_internships,
            "scatter_points": scatter_points
        }
        
        return stats, chart_data
        
    except Exception as e:
        print(f"Error fetching dashboard metrics: {e}")
        return get_default_stats()
    finally:
        conn.close()

def get_default_stats():
    """Default values to return when database is empty or queries fail."""
    stats = {
        "total_records": 0,
        "avg_placement": 0,
        "avg_resume": 0,
        "avg_cgpa": 0.0
    }
    chart_data = {
        "placed_count": 0,
        "not_placed_count": 0,
        "avg_tech": 0,
        "avg_comm": 0,
        "avg_projects": 0,
        "avg_certifications": 0,
        "avg_internships": 0,
        "scatter_points": []
    }
    return stats, chart_data
