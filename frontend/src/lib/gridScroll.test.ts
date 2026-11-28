import { describe, expect, it } from 'vitest'
import { revealCell, revealColumn, scrollDeltaToReveal, scrollTopForRow } from './gridScroll'

describe('scrollDeltaToReveal', () => {
  const clear = { start: 90, end: 500 }

  it('leaves a cell that is already clear of the sticky area alone', () => {
    expect(scrollDeltaToReveal({ start: 120, end: 153 }, clear)).toBe(0)
  })

  it('scrolls back when the cell is inside the container but under the sticky header', () => {
    // top 60 is "visible" to scrollIntoView, yet the 90px header covers it.
    expect(scrollDeltaToReveal({ start: 60, end: 93 }, clear)).toBe(-30)
  })

  it('scrolls forward by the overshoot when the cell is past the far edge', () => {
    expect(scrollDeltaToReveal({ start: 480, end: 513 }, clear)).toBe(13)
  })

  it('aligns an oversized cell to the start instead of hiding its beginning', () => {
    expect(scrollDeltaToReveal({ start: 100, end: 700 }, clear)).toBe(10)
  })
})

describe('scrollTopForRow', () => {
  const ROW = 33
  it('keeps the position when the row is already in the clear viewport', () => {
    expect(scrollTopForRow(10, ROW, 300, 500, 90)).toBe(300)
  })
  it('puts a row above the viewport directly under the header', () => {
    expect(scrollTopForRow(0, ROW, 3000, 500, 90)).toBe(0)
  })
  it('puts a row below the viewport on its last visible line', () => {
    // clear height 410; row 999 spans 32967..33000 -> scrollTop 32590
    expect(scrollTopForRow(999, ROW, 0, 500, 90)).toBe(32590)
  })
})

describe('revealCell', () => {
  const rect = (left: number, top: number, width: number, height: number) =>
    ({ left, top, right: left + width, bottom: top + height, width, height, x: left, y: top, toJSON: () => ({}) }) as DOMRect

  function setup(cellRect: DOMRect) {
    const container = document.createElement('div')
    const cell = document.createElement('div')
    container.getBoundingClientRect = () => rect(100, 200, 800, 500)
    Object.defineProperty(container, 'clientHeight', { value: 500 })
    Object.defineProperty(container, 'clientWidth', { value: 800 })
    container.scrollTop = 400
    container.scrollLeft = 300
    cell.getBoundingClientRect = () => cellRect
    return { container, cell }
  }

  it('scrolls up when the cell sits under the header', () => {
    // 40px below the container top, header is 90px tall.
    const { container, cell } = setup(rect(500, 240, 120, 33))
    revealCell(container, cell, { top: 90, left: 30, pinnedHorizontally: false })
    expect(container.scrollTop).toBe(350)
    expect(container.scrollLeft).toBe(300)
  })

  it('scrolls left when the cell sits under the frozen columns', () => {
    // 100px right of the container's left edge, frozen area is 180px wide.
    const { container, cell } = setup(rect(200, 400, 120, 33))
    revealCell(container, cell, { top: 90, left: 180, pinnedHorizontally: false })
    expect(container.scrollLeft).toBe(220)
    expect(container.scrollTop).toBe(400)
  })

  it('rounds a fractional distance away from zero so no sliver stays covered', () => {
    // 75.5px below the container top under a 90px header: 14.5px short.
    const { container, cell } = setup(rect(500, 275.5, 120, 33))
    revealCell(container, cell, { top: 90, left: 30, pinnedHorizontally: false })
    expect(container.scrollTop).toBe(385)
  })

  it('never scrolls sideways for a pinned cell', () => {
    const { container, cell } = setup(rect(130, 400, 150, 33))
    revealCell(container, cell, { top: 90, left: 180, pinnedHorizontally: true })
    expect(container.scrollLeft).toBe(300)
  })
})

describe('revealColumn', () => {
  const rect = (left: number, top: number, width: number, height: number) =>
    ({ left, top, right: left + width, bottom: top + height, width, height, x: left, y: top, toJSON: () => ({}) }) as DOMRect

  function setup(headerRect: DOMRect, scrollLeft = 0) {
    const container = document.createElement('div')
    const header = document.createElement('th')
    container.getBoundingClientRect = () => rect(100, 200, 800, 500)
    Object.defineProperty(container, 'clientWidth', { value: 800 })
    container.scrollLeft = scrollLeft
    header.getBoundingClientRect = () => headerRect
    return { container, header }
  }

  it('centers an off-screen column in the clear viewport past frozen columns', () => {
    // clearLeft = 180, clearWidth = 620, header width = 120 -> targetLeft = 180 + 250 = 430
    // header left relative to container = 1200 - 100 = 1100 -> delta = 670
    const { container, header } = setup(rect(1200, 200, 120, 40), 100)
    revealColumn(container, header, { left: 180, pinnedHorizontally: false })
    expect(container.scrollLeft).toBe(770)
  })

  it('clamps scrollLeft to zero when centering would go negative', () => {
    const { container, header } = setup(rect(200, 200, 120, 40), 50)
    revealColumn(container, header, { left: 180, pinnedHorizontally: false })
    expect(container.scrollLeft).toBe(0)
  })

  it('leaves scrollLeft untouched for a pinned column', () => {
    const { container, header } = setup(rect(130, 200, 150, 40), 400)
    revealColumn(container, header, { left: 180, pinnedHorizontally: true })
    expect(container.scrollLeft).toBe(400)
  })
})
