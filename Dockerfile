FROM node:24-slim AS builder
WORKDIR /app

COPY package.json package-lock.json tsconfig.base.json ./
COPY packages/core/package.json packages/core/package.json
COPY apps/server/package.json apps/server/package.json
COPY apps/web/package.json apps/web/package.json

RUN npm ci

COPY packages/core packages/core
COPY apps/server apps/server
COPY apps/web apps/web

RUN npm run build --workspace=@pathfinder/web
RUN npm run typecheck --workspace=@pathfinder/core
RUN npm run typecheck --workspace=@pathfinder/server

FROM node:24-slim
WORKDIR /app
ENV NODE_ENV=production
ENV PORT=8080

COPY --from=builder --chown=node:node /app/package.json /app/package-lock.json /app/tsconfig.base.json ./
COPY --from=builder --chown=node:node /app/node_modules ./node_modules
COPY --from=builder --chown=node:node /app/packages/core ./packages/core
COPY --from=builder --chown=node:node /app/apps/server ./apps/server
COPY --from=builder --chown=node:node /app/apps/web/dist ./apps/web/dist

USER node
EXPOSE 8080
CMD ["npx", "tsx", "apps/server/src/index.ts"]
