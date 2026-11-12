# syntax=docker/dockerfile:1
# --- build: static bundle (mock API is dev-only and not included in the production bundle) ---
FROM node:22-alpine AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
RUN npm run build

# --- serve: nginx, proxying /api and /healthz to the gateway ---
FROM nginx:1.27-alpine
# Rendered by the official entrypoint (envsubst) into /etc/nginx/conf.d/default.conf
ENV GATEWAY_URL=http://gateway:8000
# makes the official entrypoint export NGINX_LOCAL_RESOLVERS (the DNS servers of /etc/resolv.conf) for the template
ENV NGINX_ENTRYPOINT_LOCAL_RESOLVERS=1
COPY nginx.conf.template /etc/nginx/templates/default.conf.template
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 80
HEALTHCHECK --interval=30s --timeout=3s --retries=3 CMD wget -qO- http://127.0.0.1/nginx-health || exit 1
