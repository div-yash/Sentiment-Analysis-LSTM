# use pyhton base image
FROM python:3.10-slim

#set working dir
WORKDIR /app

#copy files
COPY requirements.txt requirements.txt

#install dependencies
RUN pip install --no-cache-dir -r requirements.txt

#copy project files
COPY . .

#expose flask port
EXPOSE 5000

#run flask app
CMD ["python", "app.py"]