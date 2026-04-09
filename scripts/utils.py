from datetime import datetime

def get_current_timestamp():
    now = datetime.now()
    return now.strftime("%H:%M:%S_%d_%m_%Y")