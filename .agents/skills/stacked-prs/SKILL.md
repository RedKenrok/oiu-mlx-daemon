---
name: stacked-prs
description: Use when work needs a branch that is not merged yet, when you open a pull request on top of another one, when a pull request below another one was merged, or when a pull request has a merge conflict.
---

# Stacked pull requests

The maintainer squashes every pull request. Never ask for a merge commit, and never leave a conflict for the maintainer to find.

A stacked pull request has another branch as its base instead of `main`. Its page then shows only its own changes. The repository deletes a merged branch, and GitHub then moves the next pull request to `main`. The squash gives `main` one new commit, but the next branch still holds the original ones. So Git sees the same change twice, and reports a conflict where both pull requests changed the same lines. The next branch needs the step [below](#after-a-squash) each time.

## Open

- Base a branch on `origin/main`. Stack it only when it needs the code of another open branch. When two branches only change a few of the same lines, keep them apart and say which one to merge first.
- Keep a stack at two or three levels. Wait for a merge, or put the work into one pull request, before you go deeper.
- Create it with `gh pr create --base LOWER --head UPPER`, and start the description with "Stacked on #NUMBER." Tell the user the order in which to merge.
- Never rewrite commits of a lower branch after the next branch was made.
- Use a worktree when another agent works in the main checkout.

## After a squash

Add `main` to the next branch, with the head of the squashed branch as the common start. Git then sees only what the next branch adds. This adds one commit and needs no force push. `NUMBER` is the squashed pull request, and `UPPER` the next branch:

```sh
git fetch origin --prune
lower=$(gh pr view NUMBER --json headRefOid --jq .headRefOid)
git merge-base --is-ancestor "$lower" origin/UPPER && tree=$(git merge-tree --write-tree --merge-base="$lower" origin/main origin/UPPER) &&
    commit=$(git commit-tree "$tree" -p origin/UPPER -p origin/main -m "Merge main into UPPER" -m "Signed-off-by: $(git config user.name) <$(git config user.email)>") &&
    git push origin "$commit:refs/heads/UPPER"
```

- When `merge-tree` fails, it names the files with a real conflict, and nothing is pushed. Solve those in a worktree of `UPPER`, and make the commit with the same two parents.
- When `$lower` is not an ancestor of `UPPER`, the lower branch got commits after the next one was made. Use `git merge-base "$lower" origin/UPPER` as the common start.
- Only the next branch needs this now. The one above it follows after the next squash.
- Do this only for branches of your own pull requests, and never for `main`. Pull the branch in each worktree that has it checked out.

## Check the others

After each merge and each push, look at all open pull requests, so that the user does not have to report conflicts:

```sh
gh pr list --json number,title,baseRefName,mergeable
```

`UNKNOWN` means that GitHub is still computing the answer, so ask again. For `CONFLICTING`, resolve the conflict, keep the intent of both sides, and run the checks of `AGENTS.md` again before you push. Update the description when the change or its base is different now.
