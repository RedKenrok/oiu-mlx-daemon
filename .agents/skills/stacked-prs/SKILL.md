---
name: stacked-prs
description: Open, update and repair pull requests that build on each other. Use when work needs a branch that is not merged yet, when a pull request below another one was merged, or when a pull request has a merge conflict.
---

# Stacked pull requests

A stacked pull request has another branch as its base instead of `main`. Its page then shows only its own changes. The repository deletes a merged branch, and GitHub then moves the next pull request to `main`. How the lower pull request was merged decides what happens next:

- **Merge commit.** `main` gets the original commits, so Git knows that the next branch already holds them. The next pull request needs no rebase.
- **Squash.** `main` gets one new commit, and the next branch still holds the original ones. Git then reports a conflict where both pull requests changed the same lines.

So the maintainer merges a pull request that has another one on top with "Create a merge commit". The others, and the last one of a stack, can use squash. Never rewrite commits of a lower branch after the next branch was made, unless you move the next branch in the same step.

## Open

- Base a branch on `origin/main` when it does not need open work. Stack it when it needs another open branch, or changes the same lines.
- Create it with `gh pr create --base LOWER --head UPPER`, and start the description with "Stacked on #NUMBER."
- Keep a stack at two or three levels. Tell the user the order in which to merge, and which ones need a merge commit.
- Use a worktree when another agent works in the main checkout.

## After a squash merge

After a merge commit, only check the other pull requests, as described below. After a squash merge, move only the commits that the merged branch did not have. `TOP` is the highest branch of the stack, and `NUMBER` is the merged pull request:

```sh
git fetch origin --prune
lower=$(gh pr view NUMBER --json headRefOid --jq .headRefOid)
git switch TOP
git rebase --update-refs --onto origin/main "$lower"
```

`--update-refs` also moves the branches between `main` and `TOP`, except a branch that is checked out in another worktree. Push each moved branch with `git push --force-with-lease origin BRANCH`. Do this only for branches of your own pull requests, and never for `main`.

This needs a branch without merge commits, of which `$lower` is an ancestor (`git merge-base --is-ancestor "$lower" TOP`). Otherwise, merge `origin/main` into the branch.

## Check the others

After each merge and each push, look at all open pull requests, so that the user does not have to report conflicts:

```sh
gh pr list --json number,title,baseRefName,mergeable
```

`UNKNOWN` means that GitHub is still computing the answer, so ask again. For `CONFLICTING`, resolve the conflict, keep the intent of both sides, and run the checks of `AGENTS.md` again before you push. Update the description when the change or its base is different now.
