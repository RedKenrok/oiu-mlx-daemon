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

Run the script of this skill from the checkout, after each squash of a pull request that has another one on top:

```sh
sh .agents/skills/stacked-prs/update-stack.sh
```

It finds the next pull request itself, adds `main` to its branch, and pushes that. Git then sees only what the branch adds. The script adds one commit, never force pushes, and changes no local branch or file. It leaves pull requests of other people alone, and prints nothing when there is nothing to do. The branch above the next one follows after the next squash.

- When the user merges several pull requests in a row, suggest that they keep it running with `--watch`. It says which one is ready, and ends when no pull request waits for another one.
- When it reports a real conflict, it has pushed nothing for that branch. Solve it in a worktree of that branch: run `git merge-tree --write-tree --merge-base=START origin/main origin/BRANCH` with the start that the script names, correct the files in the tree that it prints, and commit the result with `origin/BRANCH` and `origin/main` as the two parents. A plain `git merge` shows conflicts that are not real.
- Pull the branch in each worktree that has it checked out.

## Check the others

After each merge and each push, look at all open pull requests, so that the user does not have to report conflicts:

```sh
gh pr list --json number,title,baseRefName,mergeable
```

`UNKNOWN` means that GitHub is still computing the answer, so ask again. For `CONFLICTING`, resolve the conflict, keep the intent of both sides, and run the checks of `AGENTS.md` again before you push. Update the description when the change or its base is different now.
