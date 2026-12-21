"use client";

import { useState } from "react";
import { Check, ChevronDown, FolderOpen, Loader2, Trash2 } from "lucide-react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { cn } from "@/lib/utils";

import { useStudio } from "./studio-context";

/**
 * The project list.
 *
 * Projects live on the device, so this is the way back into work that was
 * closed earlier, and the way to throw work away that is no longer wanted.
 */
export function ProjectMenu() {
  const {
    project,
    projectId,
    projects,
    storage,
    openProject,
    deleteProject,
    newProject,
    saveNow,
  } = useStudio();
  const [busy, setBusy] = useState(false);

  const status = storage.error
    ? "Not saved"
    : storage.saving
      ? "Saving"
      : storage.available
        ? storage.savedAt
          ? "Saved"
          : "Not saved yet"
        : "Not saved";

  return (
    <div className="flex items-center gap-2">
      <span
        data-testid="save-status"
        className={cn(
          "hidden text-[10px] lg:inline",
          storage.available ? "text-white/35" : "text-amber-300/70",
        )}
        title={storage.error ?? "Projects are kept in this browser."}
      >
        {status}
      </span>

      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <Button
            variant="outline"
            className="h-8 border-white/15 bg-white/[0.03] px-2.5 text-[11px] text-white/80 hover:bg-white/10 hover:text-white"
            aria-label="Projects"
          >
            {busy ? (
              <Loader2 className="size-3.5 animate-spin" />
            ) : (
              <FolderOpen className="size-3.5" />
            )}
            <ChevronDown className="size-3 text-white/50" />
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent
          align="end"
          className="w-72 border-white/10 bg-[#12121a] text-white"
        >
          <DropdownMenuLabel className="text-[11px] text-white/50">
            Projects on this device
          </DropdownMenuLabel>
          <DropdownMenuSeparator className="bg-white/10" />

          {projects.length === 0 ? (
            <p className="px-2 py-3 text-[11px] text-white/45">
              No projects yet. The one you are making is saved automatically.
            </p>
          ) : (
            projects.map((entry) => (
              <DropdownMenuItem
                key={entry.id}
                onSelect={() => {
                  if (entry.id === projectId) return;
                  setBusy(true);
                  void openProject(entry.id)
                    .catch(() => {
                      toast.error("That project could not be opened.");
                    })
                    .finally(() => setBusy(false));
                }}
                className="flex items-start gap-2 text-[11px] text-white/85 focus:bg-white/10"
              >
                <Check
                  className={cn(
                    "mt-0.5 size-3.5 shrink-0",
                    entry.id === projectId ? "text-[#3764db]" : "text-transparent",
                  )}
                />
                <span className="min-w-0 flex-1">
                  <span className="block truncate">{entry.name}</span>
                  <span className="block text-[10px] text-white/40">
                    {entry.clipCount} clip{entry.clipCount === 1 ? "" : "s"} ·{" "}
                    {entry.assetCount} file{entry.assetCount === 1 ? "" : "s"}
                  </span>
                </span>
                <span
                  role="button"
                  tabIndex={0}
                  aria-label={`Delete ${entry.name}`}
                  className="grid size-6 shrink-0 place-items-center rounded-md text-white/40 transition hover:bg-rose-500/20 hover:text-rose-200"
                  onClick={(event) => {
                    event.stopPropagation();
                    event.preventDefault();
                    setBusy(true);
                    void deleteProject(entry.id).finally(() => setBusy(false));
                  }}
                  onKeyDown={(event) => {
                    if (event.key !== "Enter" && event.key !== " ") return;
                    event.stopPropagation();
                    event.preventDefault();
                    setBusy(true);
                    void deleteProject(entry.id).finally(() => setBusy(false));
                  }}
                >
                  <Trash2 className="size-3.5" />
                </span>
              </DropdownMenuItem>
            ))
          )}

          <DropdownMenuSeparator className="bg-white/10" />
          <DropdownMenuItem
            onSelect={() => {
              void newProject();
            }}
            className="text-[11px] text-white/85 focus:bg-white/10"
          >
            New project
          </DropdownMenuItem>
          <DropdownMenuItem
            onSelect={() => {
              void saveNow();
            }}
            className="text-[11px] text-white/85 focus:bg-white/10"
          >
            Save now
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
    </div>
  );
}
