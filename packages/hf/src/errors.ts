/** Base class for all Hugging Face integration errors. */
export class HfError extends Error {
  constructor(
    message: string,
    readonly code: string,
  ) {
    super(message);
    this.name = "HfError";
  }
}

export class RepoNotFoundError extends HfError {
  constructor(readonly repoId: string) {
    super(`Model repo not found: ${repoId}`, "REPO_NOT_FOUND");
    this.name = "RepoNotFoundError";
  }
}

export class GatedRepoError extends HfError {
  constructor(readonly repoId: string) {
    super(`Model repo is gated or private: ${repoId}. Provide an access token.`, "GATED_REPO");
    this.name = "GatedRepoError";
  }
}

export class RateLimitedError extends HfError {
  constructor() {
    super("Rate limited by the Hugging Face Hub. Try again shortly.", "RATE_LIMITED");
    this.name = "RateLimitedError";
  }
}

export class NoConfigError extends HfError {
  constructor(readonly repoId: string) {
    super(`No config.json found for ${repoId}.`, "NO_CONFIG");
    this.name = "NoConfigError";
  }
}

export class InsufficientModelDataError extends HfError {
  constructor(readonly repoId: string) {
    super(
      `Could not determine the size of ${repoId} from the Hub. Enter parameters manually.`,
      "INSUFFICIENT_DATA",
    );
    this.name = "InsufficientModelDataError";
  }
}

export class HfNetworkError extends HfError {
  constructor(message: string) {
    super(message, "NETWORK");
    this.name = "HfNetworkError";
  }
}
