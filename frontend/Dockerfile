FROM node:20-alpine AS base

# Set working directory
WORKDIR /app

# Install dependencies
COPY package.json ./
RUN npm install

# Copy application code
COPY . .

# Expose port
EXPOSE 3000

# Default command: run Next.js in development mode
CMD ["npm", "run", "dev"]
