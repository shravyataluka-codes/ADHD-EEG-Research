import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { ResearchGuide } from "@/components/research-guide";

describe("ResearchGuide", () => {
  it("keeps the introduction concise and presents research topics as expandable details", () => {
    render(<ResearchGuide />);

    expect(screen.getByRole("heading", { name: "Beginner’s guide" })).toBeInTheDocument();
    expect(screen.getByText(/Drishti Detect is a research workspace/)).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Research details" })).toBeInTheDocument();
    const datasetTopic = screen.getByText("Dataset selection: why Mendeley?").closest("details");
    expect(datasetTopic).not.toHaveAttribute("open");
    fireEvent.click(screen.getByText("Dataset selection: why Mendeley?"));
    expect(datasetTopic).toHaveAttribute("open");

    const datasetLink = screen.getByRole("link", { name: /original Mendeley dataset/i });
    expect(datasetLink).toHaveAttribute("href", "https://data.mendeley.com/datasets/6k4g25fhzg/1");
    expect(datasetLink).toHaveAttribute("target", "_blank");
    expect(datasetLink).toHaveAttribute("rel", "noopener noreferrer");
  });

  it("identifies the four MATLAB recording groups and keeps FAQs short", () => {
    render(<ResearchGuide />);
    const datasetStructure = screen.getByText("Dataset metadata and structure").closest("details");
    fireEvent.click(screen.getByText("Dataset metadata and structure"));
    const table = within(datasetStructure!).getByRole("table");

    for (const [file, group] of [["FC.mat", "Female Controls"], ["MC.mat", "Male Controls"], ["FADHD.mat", "Female ADHD"], ["MADHD.mat", "Male ADHD"]]) {
      expect(within(table).getByText(file)).toBeInTheDocument();
      expect(within(table).getByText(group)).toBeInTheDocument();
    }

    expect(screen.getByRole("heading", { name: "Frequently asked questions" })).toBeInTheDocument();
    expect(screen.getByText("Can this application diagnose ADHD?").nextElementSibling).toHaveTextContent("No.");
    expect(screen.queryByText("Where does the dataset come from?")).not.toBeInTheDocument();
    expect(screen.queryByText("What is an epoch?")).not.toBeInTheDocument();
  });
});
