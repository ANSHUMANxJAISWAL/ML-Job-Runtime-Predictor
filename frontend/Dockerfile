FROM node:24-alpine

WORKDIR /app

# Copy dependencies list and install
COPY package*.json ./
RUN npm install

# Copy source code
COPY . .

EXPOSE 5173

# Launch dev server on host 0.0.0.0
CMD ["npm", "run", "dev"]
