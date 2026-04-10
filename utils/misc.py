from datetime import datetime

def get_current_timestamp():
    now = datetime.now()
    return now.strftime("%d-%m-%Y_%H-%M-%S")
    