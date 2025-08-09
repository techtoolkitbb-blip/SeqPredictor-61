# Multi-stage build for production deployment
FROM node:18-alpine as client-build

# Build client
WORKDIR /app/client
COPY client/package*.json ./
RUN npm ci --only=production
COPY client/ ./
RUN npm run build

# Production server
FROM node:18-alpine

WORKDIR /app

# Copy server package files
COPY package*.json ./
RUN npm ci --only=production

# Copy server source
COPY server/ ./server/

# Copy built client
COPY --from=client-build /app/client/build ./client/build

# Create uploads directory
RUN mkdir -p uploads

EXPOSE 5000

CMD ["node", "server/index.js"]