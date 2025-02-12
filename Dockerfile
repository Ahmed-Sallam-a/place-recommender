# Step 1: Use an official Python runtime as the base image
FROM python:3.9-slim

# Step 2: Set the working directory in the container
WORKDIR /app

# Step 3: Copy the requirements file into the container
COPY requirements.txt .

# Step 4: Install the dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Step 5: Copy the rest of the application code and data files
COPY . .

# Step 6: Expose the port the app runs on
EXPOSE 5000

# Step 8: Command to run the application
CMD ["python", "app.py"]